"""Linux ABBA replay from two source exports. See README.md for scopes."""

import argparse
import hashlib
import importlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BASE = "6a5a5b3e1c0f363e79755b6673bcbe1a3efa9526"
SOURCE = "0358dfcdf92dcbea1360d75ace82827425c07187acd265f476bb665295826955"
HERE = Path(__file__).resolve()
CASES = {"mbpt": 4, "rpa": 5, "ci": 6, "oxygen": 6, "sodium": 4}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted((root / "src/atomx").rglob("*.py"))
    }


def case_module(case):
    return importlib.import_module({"oxygen": "ci", "sodium": "mbpt"}.get(case, case))


def measure(module, arm, case):
    load = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    if case == "sodium":
        call, extract = module.prepare_matrix(arm)
    else:
        call, extract = module.prepare(arm, **({"Z": 8} if case == "oxygen" else {}))
    ready = time.perf_counter()
    prepared = time.process_time()
    result = call()
    end = time.perf_counter()
    done = time.process_time()
    stats = dict(
        wall_s=end - ready,
        cpu_s=done - prepared,
        total_s=end - start,
        total_cpu_s=done - cpu,
        load=[load, os.getloadavg()[0]],
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    return stats, extract(result)


def compare(ref, actual, module):
    if set(ref) != set(actual):
        raise ValueError("different outputs")
    errors = {}
    for key in ref:
        a, b = np.asarray(ref[key]), np.asarray(actual[key])
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError(f"mismatched {key}")
        if key.startswith("id_"):
            np.testing.assert_array_equal(a, b, err_msg=key)
        else:
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"nonfinite {key}")
            np.testing.assert_allclose(
                b, a, atol=module.ATOL, rtol=module.RTOL, err_msg=key
            )
            field = key.rstrip("0123456789")
            errors[field] = max(errors.get(field, 0.0), float(np.max(abs(a - b))))
    return errors


def worker(case, arm, path):
    import numba
    import scipy
    from threadpoolctl import threadpool_info

    import atomx

    if Path(atomx.__file__).resolve().parent != Path.cwd() / "src/atomx":
        raise ValueError("wrong source root")
    module = case_module(case)
    first, original = measure(module, arm, case)
    warm, arrays = measure(module, arm, case)
    compare(original, arrays, module)
    pools = [
        (p["internal_api"], p["version"], p["num_threads"])
        for p in threadpool_info()
        if p["user_api"] == "blas"
    ]
    if (
        any(n != 1 for _, _, n in pools)
        or numba.get_num_threads() != 1
        or os.sched_getaffinity(0) != {CASES[case]}
    ):
        raise ValueError("expected serial math on assigned CPU")
    if warm["peak_MiB"] > 2048:
        raise MemoryError("2 GiB per process")
    np.savez(path, **arrays)
    print(
        json.dumps(
            dict(
                arm=arm,
                first=first,
                warm=warm,
                runtime=[
                    platform.python_version(),
                    np.__version__,
                    scipy.__version__,
                    numba.__version__,
                    pools,
                ],
            ),
            allow_nan=False,
        )
    )


def paired(records, field):
    ratios = [
        records[i]["warm"][field] / records[j]["warm"][field]
        for i, j in ((0, 1), (3, 2))
    ]
    median = statistics.median(ratios)
    return dict(ratios=ratios, median=median, passed=min(ratios) > 1 and median >= 1.2)


def run(case, roots, out):
    module = case_module(case)
    records = []
    env = dict(
        os.environ,
        PYTHONPATH="src:.",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    for i, arm in enumerate("ABBA"):
        path = out / f"{case}{i}.npz"
        cmd = [
            "taskset",
            "-c",
            str(CASES[case]),
            sys.executable,
            str(HERE),
            "--worker",
            case,
            arm,
            str(path),
        ]
        record = json.loads(
            subprocess.check_output(cmd, cwd=roots[arm], env=env, text=True)
        )
        with np.load(out / f"{case}0.npz") as ref, np.load(path) as actual:
            record["max_abs"] = compare(ref, actual, module)
            if not i:
                example = {
                    k: ref[k].tolist()
                    for k in ref
                    if ref[k].size <= 10
                    and not k.startswith("id_")
                    and (k.startswith("nist") or case in ("mbpt", "rpa"))
                }
        records.append(record)
        if record["runtime"] != records[0]["runtime"]:
            raise ValueError("runtime mismatch")
        t = record["warm"]
        record["guard"] = (
            max(t["load"]) <= 8
            and t["cpu_s"] / t["wall_s"] >= 0.85
            and t["total_cpu_s"] / t["total_s"] >= 0.85
        )
        print(case, arm, t, flush=True)
    guarded = all(r["guard"] for r in records)
    return dict(
        cpu=CASES[case],
        task=digest(Path(module.__file__)),
        atol=module.ATOL,
        rtol=module.RTOL,
        baseline=example,
        records=records,
        controlled=guarded,
        method=paired(records, "wall_s") if guarded else None,
        total=paired(records, "total_s") if guarded else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    roots = {"A": args.base.resolve(), "B": args.candidate.resolve()}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    a, b = map(sources, roots.values())
    hashes = [
        hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        for m in (a, b)
    ]
    if hashes[0] != SOURCE:
        raise ValueError("baseline source mismatch")
    report = dict(
        base=BASE,
        runner=digest(HERE),
        python_tree_sha256=hashes,
        changes={
            f: [a.get(f), b.get(f)]
            for f in sorted(a.keys() | b.keys())
            if a.get(f) != b.get(f)
        },
        cases={},
    )
    for case in CASES:
        report["cases"][case] = run(case, roots, out)
        (out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    if a != sources(roots["A"]) or b != sources(roots["B"]):
        raise ValueError("source drift during measurement")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
