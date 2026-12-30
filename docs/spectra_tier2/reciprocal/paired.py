"""Single-thread, fresh-process timing. Run from the repo with PYTHONPATH=src:."""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

from scripts import tier2_cu_predict as cu

HOME = Path(__file__).resolve().parent
TEMPS = (11, 293)
INDEX = np.arange(0, 61, 10)


def subset(inputs, indices):
    xyz, k, d, decay = inputs
    return xyz, k[indices], d[indices], decay[indices]


def sample(folder, name, stage, compact):
    engine = "direct" if name[0] == "A" else "reciprocal"
    inputs, _ = cu.inputs(compact)
    electronic = subset(inputs, INDEX)
    target = folder / (name + ".npz")
    # Force Numba and Wigner warm-up using the production shape.
    cu.propagate_series(subset(inputs, slice(1)), [293], engine)
    load = [os.getloadavg()[0]]
    cpu = time.process_time()
    start = time.perf_counter()
    if stage:
        data = cu.propagate_series(electronic, TEMPS, engine)
    else:
        cu.run(compact, target, temperatures=TEMPS, engine=engine, bending=True)
    elapsed = time.perf_counter() - start
    ratio = (time.process_time() - cpu) / elapsed
    load.append(os.getloadavg()[0])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if stage:
        np.savez(
            target,
            **{
                key: np.stack([getattr(x, key) for x in data])
                for key in ("single", "full", "residual", "channels")
            },
        )
    controls = {
        k: os.getenv(k)
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    affinity = sorted(os.sched_getaffinity(0))
    return dict(
        name=name,
        engine=engine,
        stage=stage,
        seconds=elapsed,
        peak_KiB=peak,
        load=load,
        cpu_ratio=ratio,
        affinity=affinity,
        threads=controls,
        guard=affinity == [8]
        and set(controls.values()) == {"1"}
        and ratio >= 0.85
        and max(load) <= 8,
        sources={
            Path(mod.__file__).name: cu.foil.sha256(Path(mod.__file__))
            for mod in (
                cu,
                cu.real_space,
                cu.reciprocal,
                cu.closed_paths,
                cu.debye,
                cu.shells,
                cu.bend,
                cu.foil,
            )
        },
        driver=cu.foil.sha256(Path(__file__)),
        input=cu.foil.sha256(compact),
    )


def summarize(folder, records):
    first = records[0]
    for row in records:
        for key in ("driver", "input", "sources", "stage"):
            if row[key] != first[key]:
                raise ValueError(f"changed {key}")
    if first["input"] == cu.TF_SHA256:
        reference = HOME.parent / "dispersion/tf32.csv"
        expected = np.loadtxt(reference, delimiter=",", skiprows=1).reshape(10, 61, 8)[
            [0, -1]
        ][:, :, [0, 1, 4, 5, 6]]
    elif first["input"] == cu.JSON_SHA256:
        reference = HOME.parent / "production/forward.csv"
        expected = np.loadtxt(reference, delimiter=",", skiprows=1).reshape(2, 61, -1)
    else:
        raise ValueError("unknown Cu phases")
    np.testing.assert_array_equal(expected[:, 0, 0], TEMPS)
    np.testing.assert_array_equal(expected[:, :, 1], np.broadcast_to(cu.GRID, (2, 61)))
    errors = {}
    with np.load(folder / "A1.npz") as old:
        for row in records:
            with np.load(folder / (row["name"] + ".npz")) as cur:
                np.testing.assert_array_equal(cur["channels"], [1929, 1929])
                assert np.max(cur["residual"]) <= 1e-9
                for k in old.files:
                    if k == "metadata":
                        continue
                    np.testing.assert_allclose(cur[k], old[k], rtol=0, atol=1e-9)
                    errors[k] = max(
                        errors.get(k, 0.0), float(np.max(abs(cur[k] - old[k])))
                    )
                if not first["stage"]:
                    np.testing.assert_array_equal(cur["temperatures_K"], TEMPS)
                    for j, k in enumerate(("chi", "delta_chi", "combined"), 2):
                        np.testing.assert_allclose(
                            cur[k], expected[:, :, j], rtol=0, atol=1e-9
                        )
                        errors["ref_" + k] = max(
                            errors.get("ref_" + k, 0.0),
                            float(np.max(abs(cur[k] - expected[:, :, j]))),
                        )
    old, new = records[::3], records[1:3]
    ratios = [a["seconds"] / b["seconds"] for a, b in zip(old, new, strict=True)]
    return dict(
        runs=records,
        temperatures=TEMPS,
        grid_indices=INDEX.tolist() if first["stage"] else list(range(61)),
        old_s=median(r["seconds"] for r in old),
        new_s=median(r["seconds"] for r in new),
        old_MiB=median(r["peak_KiB"] for r in old) / 1024,
        new_MiB=median(r["peak_KiB"] for r in new) / 1024,
        max_difference=errors,
        reference=cu.foil.sha256(reference),
        ratios=ratios,
        speedup=median(ratios),
        passed=all(r["guard"] for r in records)
        and median(ratios) >= 1.2
        and min(ratios) > 1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--stage", action="store_true")
    p.add_argument(
        "--tf", action="store_true", help="time the fixed Thomas-Fermi input"
    )
    p.add_argument("--name", choices=["A1", "B1", "B2", "A2"])
    a = p.parse_args()
    if a.name:
        record = sample(
            a.folder, a.name, a.stage, cu.TF_COMPACT if a.tf else cu.COMPACT
        )
        (a.folder / (a.name + ".json")).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        print(a.name, record["seconds"], record["guard"], flush=True)
    else:
        a.folder.mkdir(parents=True, exist_ok=False)
        records = []
        for case in ["A1", "B1", "B2", "A2"]:
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--name", case], check=True
            )
            records.append(json.loads((a.folder / (case + ".json")).read_text()))
        report = summarize(a.folder, records)
        (a.folder / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(report["speedup"], report["max_difference"], report["passed"])
        if not report["passed"]:
            raise SystemExit(1)
