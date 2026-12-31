"""Compare the 6a5a5b3e threaded predictor and the spawned pool on the same four CPUs."""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
THREADS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def cpu_seconds():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def trial(tag, output):
    import numba
    import scipy
    from threadpoolctl import threadpool_info

    from scripts import cu_k_satellite_predict as live

    warnings.simplefilter("error", RuntimeWarning)
    os.sched_setaffinity(0, range(8, 12))
    if Path(live.__file__).resolve().parent != Path.cwd() / "scripts":
        raise ValueError("predictor imported from wrong root")
    before = live.sources()
    if any(os.getenv(k) != "1" for k in THREADS) or numba.get_num_threads() != 1:
        raise ValueError("use single threaded kernels")
    if any(x["num_threads"] != 1 for x in threadpool_info() if x["user_api"] == "blas"):
        raise ValueError("uncontrolled BLAS parallelism")
    temps = [11.0, 293.0]
    (xyz, p, phases, decay), _ = live.inputs()
    live.cu.propagate_series(
        (xyz, p[:1], phases[:1], decay[:1]), temps, "reciprocal", refine=True
    )
    options = {} if tag.startswith("A") else dict(executor="process")
    load = os.getloadavg()[0]
    start = cpu_seconds()
    now = time.perf_counter()
    data = live.predict(temps, workers=4, refine=True, **options)
    np.savez_compressed(output / f"{tag}.npz", **data)
    wall = time.perf_counter() - now
    cpu = cpu_seconds() - start
    end = os.getloadavg()[0]
    if before != live.sources() or not np.all(
        (data["residual"] >= 0) & (data["residual"] < 1e-13)
    ):
        raise ArithmeticError("source drift or failed refinement")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    if peak + 4 * child > 6144:
        raise MemoryError("conservative 6 GiB limit")
    print(
        json.dumps(
            dict(
                tag=tag,
                seconds=wall,
                cpu_seconds=cpu,
                cpu_ratio=cpu / wall,
                load=[load, end],
                cpus=sorted(os.sched_getaffinity(0)),
                parent_MiB=peak,
                max_child_MiB=child,
                guard=cpu / wall >= 0.85 and max(load, end) <= 8,
                versions=[
                    sys.version.split()[0],
                    np.__version__,
                    scipy.__version__,
                    numba.__version__,
                ],
                max_residual=float(data["residual"].max()),
            ),
            allow_nan=False,
        )
    )


def paired(base, candidate, output):
    from scripts import cu_k_satellites as model

    output = output.resolve()
    output.mkdir()
    old = HERE.parents[1] / "spectra_tier2/kgrid/paired.json"
    sources = {
        "A": json.loads(old.read_text())["candidate"],
        "B": json.loads(HERE.with_name("live.json").read_text())["meta"]["sources"],
    }
    rows = {}
    for tag in ["A1", "B1", "B2", "A2"]:
        root = (base if tag[0] == "A" else candidate).resolve()
        env = dict(os.environ, PYTHONPATH="src:.", **dict.fromkeys(THREADS, "1"))
        cmd = [sys.executable, str(HERE), str(output), "--tag", tag]
        item = json.loads(subprocess.check_output(cmd, env=env, cwd=root, text=True))
        rows[tag] = item
        if item["versions"] != rows["A1"]["versions"]:
            raise ValueError("runtime mismatch")
        with np.load(output / f"{tag}.npz") as data, np.load(output / "A1.npz") as ref:
            meta = json.loads(data["metadata"].item())
            if (
                meta["sources"] != sources[tag[0]]
                or not meta["refine"]
                or meta["workers"] != 4
                or (tag[0] == "B" and meta["executor"] != "process")
            ):
                raise ValueError("unexpected predictor sources or backend")
            for key in ("k", "k_input", "temperatures_K", "available"):
                np.testing.assert_array_equal(data[key], ref[key])
            for key in ("chi", "chi_input", "residual"):
                np.testing.assert_allclose(
                    data[key], ref[key], rtol=0, atol=1e-9, equal_nan=False
                )
                item[key + "_error"] = float(np.max(abs(data[key] - ref[key])))
        print(item, flush=True)
    ratios = [rows["A" + i]["seconds"] / rows["B" + i]["seconds"] for i in "12"]
    guarded = all(x["guard"] for x in rows.values())
    summary = dict(
        sources=sources,
        timing_script=model.sha(HERE),
        runs=list(rows.values()),
        ratios=ratios,
        median=float(np.median(ratios)),
        guarded=guarded,
        passed=bool(guarded and min(ratios) > 1 and np.median(ratios) >= 1.2),
    )
    (output / "cu_times.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--candidate", type=Path)
    ap.add_argument("--tag")
    args = ap.parse_args()
    if args.tag:
        trial(args.tag, args.output)
    else:
        paired(args.base, args.candidate, args.output)
