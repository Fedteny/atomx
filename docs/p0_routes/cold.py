"""First invocation of the three primary atomic cases with empty Numba caches."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import paired


def measure(case, roots, directory):
    records = []
    module = paired.case_module(case)
    for i, arm in enumerate("ABBA"):
        path = directory / f"{case}{i}.npz"
        cache = path.with_suffix(".cache")
        cache.mkdir()
        env = dict(
            os.environ,
            NUMBA_CACHE_DIR=str(cache),
            PYTHONPATH="src:.",
            PYTHONHASHSEED="0",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
        )
        cmd = [
            "taskset",
            "-c",
            str(paired.CASES[case]),
            sys.executable,
            str(paired.HERE),
            "--worker",
            case,
            arm,
            str(path),
        ]
        row = json.loads(
            subprocess.check_output(cmd, cwd=roots[arm], env=env, text=True)
        )
        with np.load(directory / f"{case}0.npz") as ref, np.load(path) as actual:
            paired.compare(ref, actual, module)
        t = row["first"]
        records.append(dict(arm=arm, **t))
        print(case, arm, t, flush=True)
    guarded = all(
        max(r["load"]) <= 8 and r["total_cpu_s"] >= 0.85 * r["total_s"] for r in records
    )
    return dict(cpu=paired.CASES[case], records=records, controlled=guarded)


def main():
    base, candidate, out = (Path(arg).resolve() for arg in sys.argv[1:])
    out.mkdir()
    roots = {"A": base, "B": candidate}
    tasks = ["mbpt", "rpa", "ci"]
    reference = paired.HERE.with_name("results.json")
    with ThreadPoolExecutor(len(tasks)) as pool:
        jobs = {case: pool.submit(measure, case, roots, out) for case in tasks}
    results = dict(
        runner=paired.digest(Path(__file__)),
        warm=paired.digest(reference),
        cases={k: j.result() for k, j in jobs.items()},
    )
    (out / "cold.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
