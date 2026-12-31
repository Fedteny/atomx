"""Double-temperature ABBA and full complex path replay. See bend.md."""

import hashlib
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
TARGET = Path("scripts/cu_k_bending.py")
OLD_SHA = "2af55b4d67abcc505bb962241a40492f1305b023184592c3ad12feab8b0d6cee"
TEMPERATURES = (11, 293)
ATOL = 1e-9


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(a, b):
    maximum = float(np.max(np.abs(a - b)))
    if not maximum <= ATOL:
        raise ArithmeticError(f"absolute error {maximum}")
    return maximum


def worker(path):
    import numba
    import scipy
    from scipy.special import roots_laguerre
    from threadpoolctl import threadpool_info

    from scripts import cu_k_bending as b
    from scripts import cu_k_satellite_predict as predict

    if Path(b.__file__).resolve() != Path.cwd() / TARGET:
        raise ValueError("wrong bending source root")
    (_, p, _, decay), phases = predict.inputs()
    if phases.shape != (91, 3, 13):
        raise ValueError("expected all 91 points, three sites and ell through 12")
    b.correction(11, p[:1], phases[:1], decay[:1])
    load = os.getloadavg()[0]
    start, cpu = time.perf_counter(), time.process_time()
    corrections = np.stack([b.correction(t, p, phases, decay) for t in TEMPERATURES])
    wall, cpu = time.perf_counter() - start, time.process_time() - cpu
    loads = (load, os.getloadavg()[0])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    pools = [
        (t["internal_api"], t["version"], t["num_threads"])
        for t in threadpool_info()
        if t["user_api"] == "blas"
    ]
    if (
        os.sched_getaffinity(0) != {5}
        or any(t[2] != 1 for t in pools)
        or numba.get_num_threads() != 1
    ):
        raise RuntimeError("expected serial numerical kernels on CPU 5")
    mult = b.multiplicities()
    np.testing.assert_array_equal(mult, [12] * 4 + [6] * 4)
    nodes, weights = roots_laguerre(16)
    rot = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    checks, raw = [], []
    for t, expected in zip(TEMPERATURES, corrections, strict=True):
        var, two = b.thermal(t)
        x = np.r_[0.0, np.sqrt(2 * var * nodes)]
        z = b.waves(x, p, phases, decay)
        if z.shape != (17, 8, 91) or z.dtype != np.complex128:
            raise ValueError("incomplete complex path set")
        raw.append(z)
        weighted = np.einsum("i,ijk->jk", weights, z[1:])
        changed = (weighted.real - z[0].real) * mult[:, None]
        delta = changed[1:].sum(axis=0) * np.exp(-2 * p**2 * two)
        checks.append(
            dict(
                temperature=t,
                direct=check(z[:, 0], z[0, 0]),
                rotation=check(z, b.waves(x, p, phases, decay, rotation=rot)),
                reflected=check(z, b.waves(-x, p, phases, decay)),
                reverse=check(z[:, [1, 4, 6]], z[:, [2, 5, 7]]),
                correction=check(delta, expected),
            )
        )
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 2 * 1024**2:
        raise MemoryError("2 GiB budget exceeded")
    np.savez(path, p=p, phases=phases, decay=decay, raw=raw, correction=corrections)
    print(
        json.dumps(
            dict(
                source=digest(Path(b.__file__)),
                translation=digest(Path(b.real_space.__file__)),
                inputs=[digest(predict.LOW), digest(predict.cu.TF_COMPACT)],
                runtime=[
                    platform.python_version(),
                    np.__version__,
                    scipy.__version__,
                    numba.__version__,
                    pools,
                ],
                checks=checks,
                wall_s=wall,
                cpu_s=cpu,
                peak_MiB=peak,
                loads=loads,
                guard=max(loads) <= 8 and cpu / wall >= 0.85,
            ),
            allow_nan=False,
        )
    )


def run(base, output):
    if digest(base / TARGET) != OLD_SHA:
        raise ValueError("incorrect baseline")
    output.mkdir(parents=True, exist_ok=False)
    candidate = output / "candidate"
    for folder in ("scripts", "src", "docs/spectra_tier2"):
        shutil.copytree(
            base / folder,
            candidate / folder,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    shutil.copyfile(HERE.parents[2] / TARGET, candidate / TARGET)
    env = dict(
        os.environ,
        PYTHONPATH="src:.",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    records = []
    for i, arm in enumerate("ABBA"):
        path = output / f"{i}.npz"
        cmd = ["taskset", "-c", "5", sys.executable, str(HERE), "--worker", str(path)]
        root = base if arm == "A" else candidate
        row = json.loads(subprocess.check_output(cmd, cwd=root, env=env, text=True))
        if row["source"] != digest(root / TARGET):
            raise RuntimeError("wrong source")
        if i and any(
            row[k] != records[0][k] for k in ("translation", "inputs", "runtime")
        ):
            raise ValueError("source, input or runtime drift")
        with np.load(output / "0.npz") as ref, np.load(path) as got:
            for key in ("p", "phases", "decay"):
                np.testing.assert_array_equal(ref[key], got[key])
            row["complex_error"] = check(ref["raw"], got["raw"])
            row["unbent_error"] = check(ref["raw"][:, 0], got["raw"][:, 0])
            row["correction_error"] = check(ref["correction"], got["correction"])
        records.append(row)
        print(arm, row["wall_s"], row["complex_error"], row["guard"], flush=True)
    ratios = [records[i]["wall_s"] / records[j]["wall_s"] for i, j in ((0, 1), (3, 2))]
    median = statistics.median(ratios)
    controlled = all(row["guard"] for row in records)
    report = dict(
        runner=digest(HERE),
        records=records,
        controlled=controlled,
        ratios=ratios if controlled else None,
        median=median if controlled else None,
        accepted=controlled and min(ratios) > 1 and median >= 1.2,
    )
    (output / "bend.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
