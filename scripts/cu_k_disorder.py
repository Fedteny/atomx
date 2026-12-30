"""Cu K EXAFS path covariance and temperature transfer at fixed geometry."""

import argparse
from pathlib import Path

import numpy as np

from atomx.scattering.closed_paths import closed_paths
from scripts.cu_k_solid import GRID, digest, model, site_data


def calculate(source, shell, t, output, *, lmax=12):
    with np.load(source) as f:
        a = dict(f)
    np.testing.assert_array_equal(a["k"], GRID)
    xyz, d = site_data(a, shell, lmax=lmax)
    result = model(a, shell, temperature=t, lmax=lmax)
    paths = closed_paths(xyz, a["p"], d, a["electronic"] + a["core"], temperature_K=t)
    np.testing.assert_allclose(paths["leg"][0], paths["exact"][0], atol=1e-10, rtol=0)
    if shell == 2:
        np.testing.assert_allclose(paths["leg"][0], result.single, atol=1e-10, rtol=0)
    if shell in (2, 10) and paths["count"].sum() != {2: 480, 10: 1038}[shell]:
        raise ArithmeticError("Cu path catalog incomplete")
    corrected = result.full + np.sum(paths["exact"] - paths["leg"], axis=0)
    if np.min(corrected) < -1 or not np.isfinite(corrected).all():
        raise ArithmeticError("invalid corrected intensity")
    np.savez_compressed(
        output,
        **paths,
        full=result.full,
        single=result.single,
        corrected=corrected,
        temperature=t,
        shell=shell,
        lmax=lmax,
        residual=result.residual,
        phase_sha256=digest(source),
    )
    print(shell, t, lmax, paths["count"], result.residual.max(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--shell", type=int, choices=[2, 4, 6, 8, 10], required=True)
    ap.add_argument("--lmax", type=int, choices=[12, 14], default=12)
    ap.add_argument("--temperature", type=int, nargs="+", default=[293])
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True)
    for t in args.temperature:
        calculate(
            args.source,
            args.shell,
            t,
            args.output / f"s{args.shell}_{t}_{args.lmax}.npz",
            lmax=args.lmax,
        )
