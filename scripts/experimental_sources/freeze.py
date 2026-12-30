"""Regenerate a reviewable catalog and a separate open numeric archive."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.reference_data.spectra import describe
from scripts.experimental_sources import emission, other, soft, xafs, zenodo


def collect(root, eels, rixs):
    yield from xafs.iter_records(root)
    yield from soft.iter_records(root)
    yield from other.iter_records(root, eels)
    yield from zenodo.iter_records(root)
    yield from emission.iter_records(rixs)


def freeze(rows, out):
    catalog, points = {}, {}
    for meta, x, y in rows:
        info, a = describe(meta, x, y)
        key = info["id"]
        if key in catalog:
            raise ValueError(f"duplicate id {key}")
        catalog[key] = info
        if info["access"] == "bundled":
            # CORE65 line locations are already tracked experimental facts.
            existing_line = (
                info["kind"] == "line"
                and key.startswith("core65-")
                and info["source"] == "CORE65 Table S1"
            )
            if info["license"] not in {"CC0-1.0", "CC-BY-4.0"} and not existing_line:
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
