"""Two warm AB/BA pairs of the NiO scattering stage with identical physics."""

import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from scripts import tier2_nio_loss as ni


def main():
    """Predeclare load ≤8 (32 CPUs), CPU/wall ≥0.95 and exact replay."""
    if len(os.sched_getaffinity(0)) != 1 or any(
        os.environ.get(k + "_NUM_THREADS") != "1"
        for k in ("OPENBLAS", "MKL", "NUMBA", "OMP")
    ):
        raise RuntimeError("pin one CPU and one thread")
    base = ni.BASE.parent / "loss"
    saved = json.loads((base / "report.json").read_text())
    source = ni.snapshot()
    expected = np.genfromtxt(base / "prediction.csv", names=True, delimiter=",")
    if ni.digest(base / "prediction.csv") != saved["prediction_sha256"]:
        raise RuntimeError("wrong reference")
    atoms, info = ni.inputs()
    p0, p, _, rates = ni.propagation(ni.nio.GRID, info)
    rows = []
    for mode in ("warmup", "separate", "shared", "shared", "separate"):
        groups = (
            [(x,) for x in ni.MODELS]
            if mode == "separate"
            else [ni.MODELS[:3], ni.MODELS[3:]]
        )
        load0 = os.getloadavg()[0]
        start = time.perf_counter()
        cpu = time.process_time()
        result = [
            row
            for keys in groups
            for row in ni.solve(
                atoms,
                info,
                p if keys == ("dynamic",) else p0,
                {x: rates[x] for x in keys},
            )
        ]
        cpu = time.process_time() - cpu
        wall = time.perf_counter() - start
        load1 = os.getloadavg()[0]
        for key, curve, finite, checks in result:
            if not checks["passed"]:
                raise ArithmeticError("numerical checks failed")
            for tag, values in (
                ("single", curve.single),
                ("full", curve.full),
                ("window", finite),
            ):
                np.testing.assert_array_equal(values, expected[key + "_" + tag])
        rows.append(
            dict(
                mode=mode,
                wall_s=wall,
                cpu_s=cpu,
                load1min=[load0, load1],
                load_ok=max(load0, load1) <= 8 and cpu / wall >= 0.95,
            )
        )
    if ni.snapshot() != source:
        raise RuntimeError("solver changed during measurement")
    print(
        json.dumps(
            dict(
                runs=rows,
                sha256=source,
                benchmark_sha256=ni.digest(Path(__file__)),
                prediction_sha256=saved["prediction_sha256"],
                cpu=next(iter(os.sched_getaffinity(0))),
                peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
