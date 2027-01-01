"""Regenerate a reviewable catalog and a separate open numeric archive."""

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np

from atomx.reference_data.spectra import describe
from scripts.experimental_sources import (
    atomic,
    ce_n2,
    emission,
    non_xas,
    other,
    soft,
    xafs,
    zenodo,
)


def collect(root, eels, rixs):
    yield from xafs.iter_records(root)
    yield from soft.iter_records(root)
    yield from other.iter_records(root, eels)
    yield from zenodo.iter_records(root)
    yield from emission.iter_records(rixs)
    yield from non_xas.iter_xps()
    yield from non_xas.iter_xes()
    yield from non_xas.iter_optics()
    yield from atomic.iter_records()
    yield from ce_n2.iter_records()


def freeze(rows, out):
    catalog, points = {}, {}
    # Only the individually reviewed line facts may be included without
    # an open license on the underlying documents. Compare all provenance
    # fields and the value digest, not just a database name or an id prefix.
    reviewed = {
        meta["id"]: describe(meta, x, y)[0]
        for meta, x, y in chain(
            other.iter_xps(),
            non_xas.iter_xps(),
            non_xas.iter_xes(),
            atomic.iter_records(),
            ce_n2.positions(),
        )
    }
    for meta, x, y in rows:
        info, a = describe(meta, x, y)
        key = info["id"]
        if key in catalog:
            raise ValueError(f"duplicate id {key}")
        catalog[key] = info
        if info["access"] == "bundled":
            openly_licensed = info["license"] in {"CC0-1.0", "CC-BY-4.0"}
            if not openly_licensed and info != reviewed.get(key):
                raise ValueError(f"unreviewed redistribution: {key}")
            points[key] = a
    out.mkdir(parents=True, exist_ok=False)
    content = dict(version=1, records=[catalog[k] for k in sorted(catalog)])
    (out / "catalog.json").write_text(
        json.dumps(
            content, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(out / "points.npz", **{k: points[k] for k in sorted(points)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("eels", type=Path)
    p.add_argument("rixs", type=Path)
    p.add_argument("out", type=Path, help="New directory for review")
    args = p.parse_args()
    freeze(collect(args.root, args.eels, args.rixs), args.out)
