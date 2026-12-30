"""Warm single-core two-temperature profile of the original complete forward task."""

import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

import numpy as np

from scripts import cu_k_satellite_predict as live


def warm():
    (xyz, p, phases, decay), _ = live.inputs()
    live.cu.propagate_series(
        (xyz, p[:1], phases[:1], decay[:1]), [11.0, 293.0], "reciprocal"
    )


def run(out):
    before = live.sources()
    warm()
    profile = cProfile.Profile()
    start = time.perf_counter()
    profile.enable()
    np.savez_compressed(out.with_suffix(".npz"), **live.predict([11.0, 293.0]))
    profile.disable()
    elapsed = time.perf_counter() - start
    assert before == live.sources()
    stats = pstats.Stats(profile)
    rows = []
    for (filename, line, name), (_, n, own, total, _) in sorted(
        stats.stats.items(), key=lambda kv: -kv[1][3]
    ):
        if Path(filename).stem + ".py" in before and total >= 0.025:
            rows.append([Path(filename).name, line, name, n, own, total])
    out.write_text(
        json.dumps(
            dict(
                sources=before,
                seconds=elapsed,
                affinity=sorted(os.sched_getaffinity(0)),
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(elapsed, rows[:14])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
