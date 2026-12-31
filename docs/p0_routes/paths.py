"""Isolate enumeration and all closed-path contractions on one CPU."""

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from paired import digest

HERE = Path(__file__).resolve()


def trial(tag, output):
    from scripts import cu_k_satellite_predict as live

    pins = json.loads(HERE.with_name("cu_times.json").read_text())["sources"]
    if live.sources() != pins[tag[0]]:
        raise ValueError("source mismatch")
    xyz, p, d, decay = live.inputs()[0]

    def call(n):
        return live.cu.closed_paths.closed_paths_temperatures(
            xyz,
            p[:n],
            d[:n],
            decay[:n],
            temperatures_K=[11, 293],
            half_length_A=8,
            max_legs=6,
        )

    call(1)
    load = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    result = call(len(p))
    cpu = time.process_time() - cpu
    wall = time.perf_counter() - start
    record = dict(
        tag=tag,
        wall=wall,
        cpu=cpu,
        load=[load, os.getloadavg()[0]],
        MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    for r in result:
        np.testing.assert_array_equal(r["count"], live.cu.COUNT)
        np.testing.assert_array_equal(r["classes"], live.cu.CLASSES)
    np.savez(
        output, **{key: np.stack([r[key] for r in result]) for key in ("leg", "exact")}
    )
    print(json.dumps(record, allow_nan=False))


def main():
    base, candidate, out = (Path(s).resolve() for s in sys.argv[1:])
    out.mkdir()
    env = dict(
        os.environ,
        PYTHONPATH="src:.",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    records = {}
    for tag in ("A1", "B1", "B2", "A2"):
        path = out / (tag + ".npz")
        root = base if tag.startswith("A") else candidate
        cmd = [
            "taskset",
            "-c",
            "8",
            sys.executable,
            str(HERE),
            "--trial",
            tag,
            str(path),
        ]
        record = json.loads(subprocess.check_output(cmd, cwd=root, env=env, text=True))
        with np.load(out / "A1.npz") as ref, np.load(path) as data:
            for k in ref:
                np.testing.assert_allclose(
                    data[k], ref[k], atol=1e-9, rtol=0, equal_nan=False
                )
                record[k] = float(abs(data[k] - ref[k]).max())
        records[tag] = record
        print(record, flush=True)
    ratios = [records["A" + i]["wall"] / records["B" + i]["wall"] for i in "12"]
    guarded = all(
        max(r["load"]) <= 8 and r["cpu"] >= 0.85 * r["wall"] for r in records.values()
    )
    summary = dict(
        cpu=8,
        runner=digest(HERE),
        source_record=digest(HERE.with_name("cu_times.json")),
        runs=records,
        ratios=ratios,
        guarded=guarded,
        passed=bool(guarded and min(ratios) > 1 and np.median(ratios) >= 1.2),
    )
    (out / "paths.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--trial"]:
        trial(*sys.argv[2:])
    else:
        main()
