"""Replay the five-point Cu K complex returns and the optional serial profile."""

import argparse
import cProfile
import json
import os
import pstats
import warnings
from pathlib import Path

import numpy as np

from scripts import cu_k_satellite_predict as live

rec = live.cu.reciprocal
HERE = Path(__file__).resolve().parent
T = (11, 50, 100, 150, 175, 200, 225, 250, 275, 293)


def run(base):
    (x, p, d, decay), _ = live.inputs()
    lm = rec.rs._lm(12)
    n = len(lm)
    reps, q = rec.rs._cubic_z_basis(x, d, lm)
    vec, perm, g, layout = rec._layout(x, lm, reps, q)
    ell = np.asarray(lm)[reps % n, 0]
    dist = np.linalg.norm(vec, axis=1)
    work, info = rec.zsysv_lwork(len(reps), lower=1)
    if info or len(reps) != 1929:
        raise ValueError("unexpected workspace or size")
    indices = [0, 10, 30, 60, 90]
    values = []
    for i, blocks in zip(
        indices, rec.rs._translation_blocks(vec, p[indices], 12), strict=True
    ):
        u = blocks.reshape(-1, n)
        b = np.sqrt(0.5 * np.expm1(2j * d[i, reps // n, ell]))
        for temps in ((11, 293), T):
            for start in range(0, len(temps), 4):
                weights = np.stack(
                    [
                        np.exp(
                            -decay[i] * dist
                            - p[i] ** 2
                            * live.cu.debye.correlated_debye_msrd(dist, temperature_K=t)
                        )
                        for t in temps[start : start + 4]
                    ],
                    axis=1,
                )
                if base:
                    batch = tuple(rec._upper(u, w.copy(), *layout) for w in weights.T)
                else:
                    batch = tuple(
                        np.zeros((len(g), len(g)), complex) for _ in weights.T
                    )
                    rec._project(batch, u, weights, *layout)
                for h in batch:
                    single, full, residual = rec._solve(
                        h, b, perm, g, int(work.real), refine=True
                    )
                    if not 0 <= residual < 1e-13:
                        raise ArithmeticError("failed original equation")
                    values.append((single, full, residual))
                del batch, h
    return np.array(values)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    if os.sched_getaffinity(0) != {8}:
        raise ValueError("use CPU 8")
    warnings.simplefilter("error", RuntimeWarning)
    if args.profile:
        (x, p, d, decay), _ = live.inputs()
        live.cu.propagate_series(
            (x, p[:1], d[:1], decay[:1]), [11.0, 293.0], "reciprocal", refine=True
        )
        with cProfile.Profile() as profiler:
            np.savez_compressed(
                args.snapshot, **live.predict([11.0, 293.0], refine=True)
            )
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(25)
        return
    sources = live.sources()
    pinned = json.loads((HERE.parent / "p0_routes/live.json").read_text())["meta"][
        "sources"
    ]
    if args.base and sources != pinned:
        raise ValueError("wrong baseline")
    values = run(args.base)
    if not np.isfinite(values).all() or sources != live.sources():
        raise ArithmeticError("nonfinite return or source drift")
    if args.base:
        np.save(args.snapshot, values)
    else:
        expected = np.load(args.snapshot)
        np.testing.assert_allclose(values, expected, atol=1e-9, rtol=0, equal_nan=False)
        print(
            "max changes in single, full, residual",
            np.max(abs(expected - values), axis=0),
        )
    print("max residual", values[:, 2].real.max())


if __name__ == "__main__":
    main()
