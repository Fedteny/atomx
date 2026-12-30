"""A and C share one CPU. Compare B on four CPUs, including scheduling and I/O."""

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

HERE = Path(__file__).resolve().parent
THREADS = [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
]


def trial(tag, output):
    import numba
    import scipy
    from threadpoolctl import threadpool_info

    from scripts import cu_k_satellite_predict as live

    warnings.simplefilter("error", RuntimeWarning)
    old = tag.startswith("A")
    workers = 4 if tag.startswith("B") else 1
    os.sched_setaffinity(0, range(8, 8 + workers))
    before = live.sources()
    if old and before != json.loads((HERE / "profile.json").read_text())["sources"]:
        raise ValueError("expected original predictor and scattering sources")
    if any(os.getenv(k) != "1" for k in THREADS) or numba.get_num_threads() != 1:
        raise ValueError("use single threaded kernels")
    if any(x["num_threads"] != 1 for x in threadpool_info() if x["user_api"] == "blas"):
        raise ValueError("uncontrolled BLAS parallelism")
    temps = [11.0, 293.0]
    (xyz, p, phases, decay), _ = live.inputs()
    live.cu.propagate_series(
        (xyz, p[:1], phases[:1], decay[:1]),
        temps,
        "reciprocal",
        **({} if old else {"refine": True}),
    )
    options = {} if old else dict(workers=workers, refine=True)
    load = os.getloadavg()[0]
    start = time.process_time()
    now = time.perf_counter()
    data = live.predict(temps, **options)
    np.savez_compressed(output / f"{tag}.npz", **data)
    wall = time.perf_counter() - now
    cpu = time.process_time() - start
    end = os.getloadavg()[0]
    if before != live.sources():
        raise ArithmeticError("sources changed")
    print(
        json.dumps(
            dict(
                tag=tag,
                seconds=wall,
                cpu_seconds=cpu,
                cpu_ratio=cpu / wall,
                load=[load, end],
                cpus=sorted(os.sched_getaffinity(0)),
                MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                guard=cpu / wall >= 0.85 and max(load, end) <= 8,
                versions=dict(
                    python=sys.version.split()[0],
                    numpy=np.__version__,
                    scipy=scipy.__version__,
                    numba=numba.__version__,
                ),
                max_residual=float(data["residual"].max()),
            ),
            allow_nan=False,
        )
    )


def paired(base, output):
    from scripts import cu_k_satellite_predict as live
    from scripts import cu_k_satellites as model

    output.mkdir()
    rows = {}
    sources = live.sources()
    old = json.loads((HERE / "profile.json").read_text())["sources"]
    for tag in ["A1", "C1", "B1", "B2", "C2", "A2"]:
        root = base.resolve() if tag[0] == "A" else HERE.parents[2]
        env = dict(os.environ, PYTHONPATH=f"{root / 'src'}:{root}")
        cmd = [sys.executable, str(Path(__file__).resolve()), str(output), "--tag", tag]
        raw = subprocess.check_output(cmd, env=env, text=True)
        item = json.loads(raw)
        rows[tag] = item
        with (
            np.load(output / f"{tag}.npz", allow_pickle=False) as data,
            np.load(output / "A1.npz", allow_pickle=False) as ref,
        ):
            meta = json.loads(data["metadata"].item())
            if meta["sources"] != (old if tag[0] == "A" else sources):
                raise ValueError("unexpected predictor source")
            for key in [
                "k",
                "k_input",
                "temperatures_K",
                "available",
                "chi",
                "chi_input",
                "residual",
            ]:
                np.testing.assert_allclose(data[key], ref[key], rtol=0, atol=1e-9)
            item["chi_error"] = float(np.max(np.abs(data["chi"] - ref["chi"])))
        print(item, flush=True)
    ratios = {
        tag: [rows["A" + i]["seconds"] / rows[tag + i]["seconds"] for i in "12"]
        for tag in "BC"
    }
    guarded = all(x["guard"] for x in rows.values())
    summary = dict(
        baseline=old,
        candidate=sources,
        timing_script=model.sha(Path(__file__)),
        runs=list(rows.values()),
        ratios=ratios,
        median={key: float(np.median(v)) for key, v in ratios.items()},
        guarded=guarded,
        passed=bool(guarded and min(ratios["B"]) > 1 and np.median(ratios["B"]) >= 1.2),
    )
    (output / "paired.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(ratios, guarded)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--tag")
    args = ap.parse_args()
    if args.tag:
        trial(args.tag, args.output)
    else:
        paired(args.base, args.output)
