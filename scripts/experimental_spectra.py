"""Build, inspect and extend the offline experimental spectrum database."""

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

from atomx.reference_data import spectra

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/experimental_spectra"


def _local(xas_root, eels_dir):
    if xas_root is not None:
        from scripts.experimental_sources.soft import iter_records

        yield from iter_records(xas_root)
    if eels_dir is not None:
        from scripts.experimental_sources.other import iter_eels

        yield from iter_eels(eels_dir)


def catalog(folder=CATALOG):
    data = json.loads((folder / "catalog.json").read_bytes())
    if data["version"] != 1:
        raise ValueError("unsupported collection version")
    return data["records"]


def records(*, xas_root=None, eels_dir=None, folder=CATALOG):
    """Join reviewed provenance to open arrays and optional local measurements."""
    entries = catalog(folder)
    local = {}
    for meta, x, y in _local(xas_root, eels_dir):
        info, a = spectra.describe(meta, x, y)
        if info["id"] in local:
            raise ValueError("duplicate local id")
        local[info["id"]] = (info, a)
    with np.load(folder / "points.npz", allow_pickle=False) as arrays:
        public = [r["id"] for r in entries if r["access"] == "bundled"]
        if sorted(arrays.files) != sorted(public):
            raise ValueError("bundle contents do not match access labels")
        for info in entries:
            key = info["id"]
            if info["access"] == "bundled":
                a = arrays[key]
            elif key in local:
                actual, a = local.pop(key)
                if actual != info:
                    raise ValueError(f"source metadata changed for {key}")
            else:
                yield info, None, None
                continue
            if a.shape != (
                1 if info["kind"] == "line" else 2,
                info["n"],
            ) or a.dtype != np.dtype("<f8"):
                raise ValueError(f"bad array shape or dtype for {key}")
            yield info, a[0], None if len(a) == 1 else a[1]
    if local:
        raise ValueError(f"unregistered data: {list(local)}")


def import_csv(con, description, path):
    """One position or strictly increasing x,y. No automatic units or alignment."""
    meta = json.loads(description.read_bytes())
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if meta.get("sha256", sha) != sha or meta.get("access", "local") != "local":
        raise ValueError("source hash mismatch or non-local access")
    meta.update(sha256=sha, access="local")
    meta.setdefault("scan_id", meta["id"])
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader, None)
    if header != (["x"] if meta["kind"] == "line" else ["x", "y"]):
        raise ValueError("expected CSV header x,y or x for a line")
    a = np.array(list(reader), dtype=float)
    if a.ndim != 2 or a.shape[1] != len(header):
        raise ValueError("incorrect column count")
    spectra.append(con, meta, a[:, 0], None if len(header) == 1 else a[:, 1])


def browse(con, out):
    """Write one self-contained local page. Include only records present here."""
    rows = []
    for info in spectra.find(con):
        if info["available"]:
            _, x, y = spectra.read(con, info["id"])
            info["x"] = x.tolist()
            if y is not None:
                info["y"] = y.tolist()
        rows.append(info)
    template = Path(__file__).with_name("experimental_sources") / "view.html.in"
    data = json.dumps(
        rows, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    page = template.read_text(encoding="utf-8").replace("@@SPECTRA@@", data)
    with open(
        out,
        "x",
        encoding="utf-8",
        opener=lambda path, flags: os.open(path, flags, 0o600),
    ) as f:
        f.write(page)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--db", type=Path, default=ROOT / "output/experimental_spectra/spectra.sqlite"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    build = sub.add_parser("build", help="Create a NEW SQLite file")
    build.add_argument(
        "--xas-root", type=Path, help="Local hyper-xas/xas-database for atlas L edges"
    )
    build.add_argument("--eels-dir", type=Path, help="Local EELS DB Cu and hBN files")
    sub.add_parser("verify")
    listing = sub.add_parser("list")
    for k in ["technique", "material", "element", "edge", "kind", "source", "id"]:
        listing.add_argument("--" + k)
    listing.add_argument("--available", type=int, choices=[0, 1])
    export = sub.add_parser(
        "export", help="Write numeric CSV to stdout (see list for metadata)"
    )
    export.add_argument("id")
    add = sub.add_parser(
        "add", help="Insert a local measurement into an existing database"
    )
    add.add_argument("metadata", type=Path)
    add.add_argument("csv", type=Path)
    view = sub.add_parser(
        "browse", help="Write an offline HTML snapshot, including local measurements"
    )
    view.add_argument("html", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "build":
        spectra.create(a.db, records(xas_root=a.xas_root, eels_dir=a.eels_dir))
    with spectra.connect(a.db, writable=a.cmd == "add") as con:
        if a.cmd == "add":
            import_csv(con, a.metadata, a.csv)
        if a.cmd in ("build", "verify", "browse", "add"):
            spectra.verify(con, catalog=catalog())
        if a.cmd == "list":
            criteria = {
                k: v
                for k, v in vars(a).items()
                if k not in ("cmd", "db") and v is not None
            }
            for info in spectra.find(con, **criteria):
                print(json.dumps(info, ensure_ascii=False))
        elif a.cmd == "export":
            _, x, y = spectra.read(con, a.id)
            out = csv.writer(sys.stdout, lineterminator="\n")
            out.writerow(["x"] if y is None else ["x", "y"])
            out.writerows(((v,) for v in x) if y is None else zip(x, y, strict=True))
        elif a.cmd == "browse":
            browse(con, a.html)
        else:
            print(
                dict(
                    con.execute(
                        "SELECT count(*) AS records, sum(available) AS present,sum(n*available) AS points FROM spectra"
                    ).fetchone()
                )
            )


if __name__ == "__main__":
    main()
