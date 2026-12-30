"""Alternate direct and moment-accumulated threshold convolutions."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from scripts import cu_k_satellites as model


def direct(chi, p):
    spline = CubicSpline(np.linspace(0, 9, chi.shape[1]), chi, axis=1)
    losses = np.arange(len(p.probability)) * p.step_eV
    result = []
    for k in model.K:
        e = model.sat.EV_A2 * k**2
        m = losses.searchsorted(e, side="right")
        shifted = np.sqrt((e - losses[:m]) / model.sat.EV_A2)
        w = p.probability[:m]
        result.append(spline(shifted) @ w / w.sum())
    return np.stack(result, axis=1)


def run(out):
    fixed = {
        name: os.environ.get(name)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    if set(fixed.values()) != {"1"} or os.sched_getaffinity(0) != {11}:
        raise ValueError("expected CPU 11 and one thread")
    chi, _ = model.spectra()
    p = model.kernel()
    calls = {"A": lambda: direct(chi, p), "B": lambda: model.apply(chi, p)[0]}
    a, b = calls["A"](), calls["B"]()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    records = []
    for tag in ["A1", "B1", "B2", "A2"]:
        start = os.getloadavg()[0]
        c = time.process_time()
        t = time.perf_counter()
        for _ in range(5):
            value = calls[tag[0]]()
        wall = time.perf_counter() - t
        cpu = time.process_time() - c
        end = os.getloadavg()[0]
        np.testing.assert_allclose(a, value, rtol=0, atol=1e-10)
        records.append(
            dict(
                tag=tag,
                seconds=wall / 5,
                cpu_ratio=cpu / wall,
                load=[start, end],
                guard=cpu / wall >= 0.85 and max(start, end) <= 8,
            )
        )
    ratios = [
        records[i]["seconds"] / records[j]["seconds"] for i, j in [(0, 1), (3, 2)]
    ]
    files = [
        Path(__file__),
        Path(model.__file__),
        Path(model.sat.__file__),
        model.loss.POLES,
        model.D / "threshold.csv",
        model.val.D / "dispersion/tf32.csv",
    ]
    s = dict(
        sources={f.name: model.sha(f) for f in files},
        cpu=11,
        threads=fixed,
        runs=records,
        repeats=5,
        max_abs=float(np.max(abs(a - b))),
        ratios=ratios,
        median=float(np.median(ratios)),
        passed=bool(
            min(ratios) > 1
            and np.median(ratios) >= 1.2
            and all(r["guard"] for r in records)
        ),
    )
    out.write_text(json.dumps(s, indent=2) + "\n")
    print(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
