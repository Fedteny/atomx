"""Ar 1s² response, warm ABBA, same DC, Breit, recoil and model QED."""

import argparse
import cProfile
import json
import os
import pstats
from pathlib import Path

import numpy as np

from docs.gw_p0 import ar

ORDER = (None, 6, 6, None)
JOB = (18, 5, 14)


def sources():
    return ar.sources() | {
        str(Path(__file__).resolve().relative_to(ar.xes.ROOT)): ar.xes.digest(
            Path(__file__)
        )
    }


def check(rows):
    worst = 0.0
    for base in rows:
        if base["spinors"] != rows[0]["spinors"]:
            raise ArithmeticError("different basis")
        for stage, data in base["stages"].items():
            for k, v in data.items():
                if k == "residual":
                    if not v < 1e-7:
                        raise ArithmeticError("eigen residual")
                else:
                    ref = rows[0]["stages"][stage][k]
                    worst = max(worst, float(np.max(abs(np.array(v) - ref))))
    if worst >= 1e-9:
        raise ArithmeticError("different observables")
    return worst


def run(path):
    src = sources()
    # Prime both paths and the common Z=18 model SE projector.
    for tile in ORDER[:2]:
        ar.run((18, 1, 6), tile=tile)
    cases = []
    for tile in ORDER:
        load = os.getloadavg()[0]
        with cProfile.Profile() as prof:
            item = ar.run(JOB, tile=tile)
        item["loads"] = [load, os.getloadavg()[0]]
        item["stages_s"] = {
            name: data[3]
            for (file, _, name), data in pstats.Stats(prof).stats.items()
            if Path(file).name == "pair_relativistic.py"
            and name
            in ("_magnetic", "_electric", "_state", "_apply", "_radiative", "_sms")
        }
        print(tile, item["seconds"], item["stages_s"], item["loads"], flush=True)
        cases.append(item)
        if src != sources():
            raise RuntimeError("source changed")
    worst = check(cases)
    passed = all(
        max(r["loads"]) < 16 and r["cpu_seconds"] / r["seconds"] > 0.95 for r in cases
    )
    data = dict(
        sources=src,
        affinity=sorted(os.sched_getaffinity(0)),
        cases=cases,
        max_delta=worst,
        load_pass=passed,
    )
    path.write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
