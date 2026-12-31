"""Paired 91-point Cu K calculations. Supply a 49d78939 export and this release."""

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

from docs.p0_routes.cu import THREADS, cpu_seconds
from scripts import cu_k_satellite_predict as live

HERE = Path(__file__).resolve()
CASES = {"pair": [11, 293], "ten": [11, 50, 100, 150, 175, 200, 225, 250, 275, 293]}


def trial(case, tag, output):
    import numba
    import scipy
    from threadpoolctl import threadpool_info

    warnings.simplefilter("error", RuntimeWarning)
    os.sched_setaffinity(0, range(8, 12))
    if (
        Path(live.__file__).resolve().parent != Path.cwd() / "scripts"
        or Path(live.cu.reciprocal.__file__).resolve().parents[2] != Path.cwd() / "src"
    ):
        raise ValueError("unexpected import root")
    before = live.sources()
    if any(os.getenv(k) != "1" for k in THREADS) or numba.get_num_threads() != 1:
        raise ValueError("use single threaded kernels")
    if any(x["num_threads"] != 1 for x in threadpool_info() if x["user_api"] == "blas"):
        raise ValueError("uncontrolled BLAS parallelism")
    temps = np.array(CASES[case], float)
    (x, p, d, decay), _ = live.inputs()
    live.cu.propagate_series(
        (x, p[:1], d[:1], decay[:1]), temps, "reciprocal", refine=True
    )
    load = os.getloadavg()[0]
    start = cpu_seconds()
    now = time.perf_counter()
    data = live.predict(temps, workers=4, refine=True, executor="process")
    np.savez_compressed(output / f"{case}-{tag}.npz", **data)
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


def paired(case, roots, sources, output):
    rows = {}
    for tag in ("A1", "B1", "B2", "A2"):
        env = dict(os.environ, PYTHONPATH="src:.", **dict.fromkeys(THREADS, "1"))
        cmd = [sys.executable, str(HERE), str(output), "--trial", case, tag]
        item = json.loads(
            subprocess.check_output(cmd, env=env, cwd=roots[tag[0]], text=True)
        )
        rows[tag] = item
        if item["versions"] != rows["A1"]["versions"]:
            raise ValueError("runtime mismatch")
        with (
            np.load(output / f"{case}-{tag}.npz") as data,
            np.load(output / f"{case}-A1.npz") as ref,
        ):
            meta = json.loads(data["metadata"].item())
            if (
                meta["sources"] != sources[tag[0]]
                or not meta["refine"]
                or meta["workers"] != 4
                or meta["executor"] != "process"
            ):
                raise ValueError("unexpected sources or backend")
            np.testing.assert_array_equal(data["temperatures_K"], CASES[case])
            np.testing.assert_array_equal(data["k_input"], np.arange(91) / 10)
            for key in ("k", "k_input", "temperatures_K", "available"):
                np.testing.assert_array_equal(data[key], ref[key])
            for key in ("chi", "chi_input", "residual"):
                np.testing.assert_allclose(
                    data[key], ref[key], rtol=0, atol=1e-9, equal_nan=False
                )
                item[key + "_error"] = float(np.max(abs(data[key] - ref[key])))
        print(case, item, flush=True)
    ratios = [rows["A" + i]["seconds"] / rows["B" + i]["seconds"] for i in "12"]
    guarded = all(x["guard"] for x in rows.values())
    return dict(
        temperatures_K=CASES[case],
        runs=list(rows.values()),
        ratios=ratios,
        median=float(np.median(ratios)),
        guarded=guarded,
        passed=bool(guarded and min(ratios) > 1 and np.median(ratios) >= 1.2),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--candidate", type=Path, default=Path.cwd())
    ap.add_argument("--trial", nargs=2)
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = ap.parse_args()
    if args.trial:
        trial(*args.trial, args.output)
        return
    if not args.base:
        ap.error("--base required")
    out = args.output.resolve()
    out.mkdir()
    old = HERE.parents[1] / "p0_routes/live.json"
    sources = dict(A=json.loads(old.read_text())["meta"]["sources"], B=live.sources())
    roots = dict(A=args.base.resolve(), B=args.candidate.resolve())
    sha = live.model.sha
    report = dict(sources=sources, runner=sha(HERE), cases={})
    for case in args.cases:
        report["cases"][case] = paired(case, roots, sources, out)
        if sha(HERE) != report["runner"]:
            raise ValueError("runner changed")
        (out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
