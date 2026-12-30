"""Check a 6 Å half-path cutoff on the same 79-site Cu phase file."""

import argparse
from pathlib import Path

import numpy as np

from atomx.scattering.closed_paths import closed_paths
from scripts.cu_k_solid import GRID, digest, site_data
from scripts.cu_k_temperature import T


def run(source, output):
    with np.load(source) as f:
        a = dict(f)
    np.testing.assert_array_equal(a["k"], GRID)
    xyz, d = site_data(a, 10)
    rows = []
    for t in T:
        paths = closed_paths(
            xyz,
            a["p"],
            d,
            a["electronic"] + a["core"],
            half_length_A=6.0,
            temperature_K=t,
        )
        if paths["count"][0] != len(xyz) - 1:
            raise ArithmeticError("not all single returns are covered")
        np.testing.assert_allclose(
            paths["leg"][0], paths["exact"][0], atol=1e-10, rtol=0
        )
        rows.append(paths)
        print(t, paths["count"], flush=True)
    np.savez_compressed(
        output,
        T=T,
        grid=GRID,
        phase_sha256=digest(source),
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    run(args.source, args.output)
