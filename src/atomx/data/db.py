"""SQLite container for atomx tabulated physical data.

Single source of truth for reference tables (FSE self-energy tables,
Wichmann–Kroll coefficients, and — as staged migration proceeds — the
Mohr/Indelicato self-energy grids, NIST Bethe logarithms, nuclear
structure and preset parameter sets).  Code keeps logic; data lives in
``atomx/data/atomx.db``, generated reproducibly by
``scripts_tmp/build_data_db.py`` from the original sources (QEDMOD v7
Fortran files, NIST compilations, ...).  Provenance (source path, sha256,
entry counts, generation time) is recorded in the ``meta`` table.

Runtime access is read-only and lazily materialised: shim modules under
:mod:`atomx.data` (``fse_tables``, ``wk_coeffs``, ...) export the same
names they always did, backed by module-level ``__getattr__`` that loads
from the DB once per process.  Hot paths therefore see in-memory dicts;
the DB is never touched per query.
"""

from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path

_DB_NAME = "atomx.db"


def db_path() -> Path:
    """Absolute path of the bundled database file."""
    return Path(__file__).resolve().parent / _DB_NAME


def connect() -> sqlite3.Connection:
    """Read-only connection (URI mode so accidental writes fail loud)."""
    con = sqlite3.connect(f"file:{db_path()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


# ---------------------------------------------------------------------------
# Generic loaders (lru_cached: one DB read per dataset per process)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def load_dict_table(dataset: str) -> dict:
    """``(z, kappa, n1, n2) -> float`` for a keyed table (e.g. FSE_PNT)."""
    with connect() as con:
        rows = con.execute(
            "SELECT z, kappa, n1, n2, value FROM fse WHERE dataset = ?",
            (dataset,),
        ).fetchall()
    return {(r["z"], r["kappa"], r["n1"], r["n2"]): r["value"] for r in rows}


@lru_cache(maxsize=1)
def load_wk_coeffs() -> dict:
    """FMN coefficient tables as nested Python structures.

    Returns ``{"P": list[36], "Q": list[16], "F": 15x5 list,
    "A": 4x8x4 list, "S": 4x4 list}`` with the Fortran 1-based indices
    shifted to 0-based, matching the previous ``wk_coeffs.py`` layout
    (P/Q as plain lists).
    """
    with connect() as con:
        rows = con.execute(
            "SELECT name, i, j, k, value FROM wk_coeff"
        ).fetchall()
    p = [0.0] * 36
    q = [0.0] * 16
    f = [[0.0] * 5 for _ in range(15)]
    a = [[[0.0] * 4 for _ in range(8)] for _ in range(4)]
    s = [[0] * 4 for _ in range(4)]
    for r in rows:
        name, i, j, k, val = (r["name"], r["i"], r["j"], r["k"], r["value"])
        if name == "P":
            p[i] = val
        elif name == "Q":
            q[i] = val
        elif name == "F":
            f[i][j] = val
        elif name == "A":
            a[i][j][k] = val
        else:
            s[i][j] = int(val)
    return {"P": p, "Q": q, "F": f, "A": a, "S": s}


@lru_cache(maxsize=None)
def dataset_meta(dataset: str) -> dict:
    """Provenance row for a dataset (source path, sha256, counts, time)."""
    with connect() as con:
        row = con.execute(
            "SELECT key, provenance, source_path, source_hash, generated_at,"
            "       n_entries FROM meta WHERE key = ?",
            (dataset,),
        ).fetchone()
    if row is None:
        raise KeyError(f"no meta row for dataset {dataset!r}")
    return dict(row)


def schema_version() -> int:
    with connect() as con:
        row = con.execute(
            "SELECT n_entries FROM meta WHERE key = 'schema_version'"
        ).fetchone()
    return int(row["n_entries"]) if row is not None else 0
