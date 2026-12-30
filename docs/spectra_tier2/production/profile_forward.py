"""Profile the production prediction once, including I/O, outside paired timings."""

import argparse
import cProfile
import json
import os
import pstats
import resource
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts import tier2_cu_predict as predict

HERE = Path(__file__).resolve().parent


def profile():
    (xyz, p, d, loss), _ = predict.inputs(predict.COMPACT)
    predict.shells.propagate((xyz, p[:1], d[:1], loss[:1]), 293)
    ref = HERE / "forward.csv"
    record = json.loads((HERE / "forward.json").read_text())
    digest = predict.foil.sha256
    if digest(ref) != record["csv_sha256"]:
        raise ValueError("reference identity changed")
    baseline = np.loadtxt(ref, delimiter=",", skiprows=1)
    baseline = baseline[baseline[:, 0] == 293]
    stats = cProfile.Profile()
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "profile.npz"
        load = [os.getloadavg()[0]]
        cpu = time.process_time()
        start = time.perf_counter()
        meta = stats.runcall(
            predict.run, predict.COMPACT, target, temperatures=(293,), bending=True
        )
        elapsed = time.perf_counter() - start
        cpu_ratio = (time.process_time() - cpu) / elapsed
        load.append(os.getloadavg()[0])
        if meta["source_sha256"] != record["metadata"]["source_sha256"]:
            raise ValueError("prediction sources changed")
        with np.load(target) as out:
            np.testing.assert_array_equal(out["k"], baseline[:, 1])
            delta = {}
            for i, key in enumerate(("chi", "delta_chi", "combined"), 2):
                delta[key] = float(np.max(abs(out[key][0] - baseline[:, i])))
                if not delta[key] <= 1e-9:
                    raise ArithmeticError(key, delta[key])
    table = pstats.Stats(stats).stats
    functions = {}
    for (source, line, name), (_cc, nc, self_time, total_time, _) in table.items():
        if total_time >= 0.1:
            functions[f"{Path(source).name}:{line}:{name}"] = {
                "calls": nc,
                "self_s": self_time,
                "cumulative_s": total_time,
            }
    return dict(
        seconds=elapsed,
        cpu_ratio=cpu_ratio,
        load=load,
        guard=cpu_ratio >= 0.85 and max(load) <= 8,
        affinity=sorted(os.sched_getaffinity(0)),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        script_sha256=digest(Path(__file__)),
        reference_sha256=digest(ref),
        metadata=meta,
        max_abs=delta,
        functions=dict(
            sorted(functions.items(), key=lambda item: -item[1]["cumulative_s"])
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = profile()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
