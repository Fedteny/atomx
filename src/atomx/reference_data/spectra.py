"""Offline experimental spectra. Preserve the reported axes and signed intensities.

A record identifies one observable, not necessarily an independent acquisition.
A line position has no intensity. Source bytes and numerical data have separate
SHA-256 identities. The SQL tables can also be queried without Python or NumPy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

_REQUIRED = [
    "id",
    "scan_id",
    "technique",
    "material",
    "element",
    "edge",
    "channel",
    "kind",
    "axis",
    "x_unit",
    "signal",
    "y_unit",
    "source",
    "url",
    "citation",
    "locator",
    "license",
    "access",
    "sha256",
    "processing",
]
_OPTIONAL = ["temperature_K", "paper_url", "conditions", "atlas_label"]
_STATS = ["n", "x_min", "x_max", "data_sha256"]
_COLUMNS = _REQUIRED + _OPTIONAL + _STATS + ["available"]
_UNITS = {
    "photon_energy": ("eV",),
    "binding_energy": ("eV",),
    "energy_loss": ("eV",),
    "emission_energy": ("eV",),
    "k": ("Å⁻¹",),
    "wavelength": ("nm", "μm"),
}
_SCHEME = f"""
PRAGMA user_version=1;
CREATE TABLE spectra (
  id TEXT PRIMARY KEY NOT NULL,
  {", ".join(k + " TEXT NOT NULL" for k in _REQUIRED[1:])},
  temperature_K REAL, paper_url TEXT, conditions TEXT, atlas_label TEXT,
  n INTEGER NOT NULL CHECK(n>0), x_min REAL NOT NULL, x_max REAL NOT NULL,
  data_sha256 TEXT NOT NULL, available INTEGER NOT NULL CHECK(available IN (0,1))
);
CREATE INDEX by_sample ON spectra(technique, material, edge);
CREATE INDEX by_scan ON spectra(scan_id);
CREATE TABLE points (
  spectrum_id TEXT NOT NULL REFERENCES spectra(id), i INTEGER NOT NULL,
  x REAL NOT NULL, y REAL, PRIMARY KEY(spectrum_id,i)
) WITHOUT ROWID;
"""


def _validate(meta):
    missing = [
        k for k in _REQUIRED if not isinstance(meta.get(k), str) or not meta[k].strip()
    ]
    extra = meta.keys() - set(_REQUIRED + _OPTIONAL + _STATS)
    if missing or extra:
        raise ValueError(f"missing {missing}, unexpected {sorted(extra)}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", meta["id"]):
        raise ValueError("invalid spectrum id")
    for field in ("url", "paper_url"):
        if field in meta:
            url = urlsplit(meta[field])
            if url.scheme != "https" or not url.hostname or url.username is not None:
                raise ValueError(f"invalid {field}")
    if meta["access"] not in ("bundled", "local") or meta["kind"] not in (
        "curve",
        "proxy",
        "line",
    ):
        raise ValueError("invalid access or kind")
    if meta["x_unit"] not in _UNITS.get(meta["axis"], ()):
        raise ValueError("axis and unit disagree")
    if (meta["kind"] == "line") != (meta["y_unit"] == "none"):
        raise ValueError("a line position must have y_unit=none")
    if "temperature_K" in meta:
        t = meta["temperature_K"]
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError("invalid temperature in K")
    if not isinstance(meta.get("conditions", {}), dict):
        raise ValueError("conditions must be an object")
    if "atlas_label" in meta and not isinstance(meta["atlas_label"], str):
        raise ValueError("invalid atlas_label")
    if not all(
        re.fullmatch("[0-9a-f]{64}", meta[k]) for k in ("sha256", "data_sha256")
    ):
        raise ValueError("invalid SHA-256")
    n, lo, hi = (meta[k] for k in _STATS[:3])
    if (
        type(n) is not int
        or n < 1
        or not (math.isfinite(lo) and math.isfinite(hi))
        or (n == 1) != (meta["kind"] == "line")
        or (lo != hi if n == 1 else lo >= hi)
    ):
        raise ValueError("invalid spectrum extent")


def describe(meta: dict, x, y) -> tuple[dict, np.ndarray]:
    """Validate and identify a single published curve or measured line position."""
    line = meta["kind"] == "line"
    if line != (y is None):
        raise ValueError("only a line position can omit intensity")
    raw = [x] if line else [x, y]
    if any(np.iscomplexobj(v) for v in raw):
        raise ValueError("expected real data")
    a = np.stack(raw).astype("<f8", copy=False)
    # SQLite REAL may store a -0.0 as an integer zero. Canonicalize only zero.
    a[a == 0] = 0
    if (
        a.ndim != 2
        or a.shape[1] == 0
        or not np.isfinite(a).all()
        or not np.all(np.diff(a[0]) > 0)
    ):
        raise ValueError("expected finite samples on a strictly increasing grid")
    info = dict(
        meta,
        n=a.shape[1],
        x_min=float(a[0, 0]),
        x_max=float(a[0, -1]),
        data_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
    )
    _validate(info)
    if any(k in meta and meta[k] != info[k] for k in _STATS):
        raise ValueError(f"{meta['id']}: changed numerical data or extent")
    return info, a


def _insert(con, meta, a):
    fields = dict(meta, available=int(a is not None))
    if "conditions" in fields:
        fields["conditions"] = json.dumps(
            fields["conditions"], ensure_ascii=False, sort_keys=True, allow_nan=False
        )
    con.execute(
        f"INSERT INTO spectra VALUES ({','.join('?' for k in _COLUMNS)})",
        tuple(fields.get(k) for k in _COLUMNS),
    )
    if a is not None:
        con.executemany(
            "INSERT INTO points VALUES(?,?,?,?)",
            (
                (meta["id"], i, float(p[0]), None if len(p) == 1 else float(p[1]))
                for i, p in enumerate(a.T)
            ),
        )


def create(path: Path, records: Iterable[tuple[dict, object, object]]) -> None:
    """Create a new database. Never replace an existing collection.

    Pass (metadata, x, y) triples. A local-only record with precomputed extent
    and digests can be registered as (metadata, None, None) without the data.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=False)
    try:
        with closing(sqlite3.connect(path)) as con, con:
            con.execute("PRAGMA foreign_keys=ON")
            con.executescript(_SCHEME)
            for meta, x, y in records:
                if x is None:
                    if (
                        y is not None
                        or meta["access"] != "local"
                        or not set(_STATS) <= meta.keys()
                    ):
                        raise ValueError(
                            "missing data for a non-local or incomplete record"
                        )
                    _validate(meta)
                    _insert(con, meta, None)
                else:
                    _insert(con, *describe(meta, x, y))
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@contextmanager
def connect(path: Path, *, writable=False) -> Iterator[sqlite3.Connection]:
    """Open a spectrum database, read-only unless explicitly requested."""
    mode = "rw" if writable else "ro"
    with (
        closing(
            sqlite3.connect(Path(path).resolve().as_uri() + f"?mode={mode}", uri=True)
        ) as con,
        con,
    ):
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        if con.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("unsupported spectrum database version")
        yield con


def append(con, meta, x, y) -> None:
    """Add a new local observation. A repeated id is an error, never an update."""
    if meta.get("access") != "local":
        raise ValueError("new measurements are local")
    _insert(con, *describe(meta, x, y))


def find(con, **filters) -> Iterator[dict]:
    """Filter exact fields, e.g. technique='EXAFS', material='NiO', available=1."""
    if filters.keys() - set(_COLUMNS):
        raise ValueError("unknown filter")
    where = " AND ".join(k + "=?" for k in filters) or "1"
    for row in con.execute(
        "SELECT * FROM spectra WHERE " + where + " ORDER BY id", tuple(filters.values())
    ):
        info = {k: v for k, v in dict(row).items() if v is not None}
        if "conditions" in info:
            info["conditions"] = json.loads(info["conditions"])
        yield info


def read(con, record_id: str) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Return metadata, x and signed y in source units after validating the digest."""
    info = next(find(con, id=record_id), None)
    if info is None:
        raise KeyError(record_id)
    if not info.pop("available"):
        raise FileNotFoundError(f"{record_id}: local data required, see {info['url']}")
    rows = con.execute(
        "SELECT x,y FROM points WHERE spectrum_id=? ORDER BY i", (record_id,)
    ).fetchall()
    if not rows or (info["kind"] == "line" and rows[0][1] is not None):
        raise ValueError(f"{record_id}: missing or inconsistent intensity")
    x, y = np.asarray(rows, dtype=float).T
    meta, a = describe(info, x, None if info["kind"] == "line" else y)
    return meta, a[0], None if len(a) == 1 else a[1]


def verify(con, *, catalog: Iterable[dict] = ()) -> None:
    """Check all available samples and, if provided, the original source records."""
    if (
        con.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        or con.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError("database integrity error")
    expected = {r["id"]: r for r in catalog}
    for info in find(con):
        present = info.pop("available")
        if expected.pop(info["id"], info) != info:
            raise ValueError(f"catalog mismatch: {info['id']}")
        if present:
            read(con, info["id"])
        else:
            _validate(info)
            if (
                info["access"] != "local"
                or con.execute(
                    "SELECT 1 FROM points WHERE spectrum_id=?", (info["id"],)
                ).fetchone()
            ):
                raise ValueError("inconsistent metadata-only entry")
    if expected:
        raise ValueError(f"missing catalog records: {list(expected)}")
