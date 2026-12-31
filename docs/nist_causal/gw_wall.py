"""ABBA and BAAB. Each repetition includes interpreter startup and JSON output."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def single(leg):
    from docs.nist_causal import gw_perf as perf

    v = perf.gw.bse.gw
    with perf.patch.object(v, "_vertices", perf.density if leg == "A" else v._vertices):
        print(json.dumps(perf.gw.run(2, 100, 5), allow_nan=False))


def batch():
    from docs.nist_causal import gw_perf as perf

    p = Path(__file__)
    d = dict(
        sources=perf.gw.sources(),
        sha=perf.xes.digest(p),
        vertex=perf.xes.digest(Path(perf.__file__)),
        affinity=sorted(os.sched_getaffinity(0)),
        runs=[],
    )
    for leg in "ABBABAAB":
        load = os.getloadavg()[0]
        t = perf_counter()
        raw = subprocess.check_output(
            [sys.executable, "-m", "docs.nist_causal.gw_wall", leg]
        )
        wall = perf_counter() - t
        end = os.getloadavg()[0]
        row = json.loads(raw)
        print(leg, wall, load, end, flush=True)
        if d["runs"]:
            perf.compare(d["runs"][0]["observables"], row)
        d["runs"].append(dict(tag=leg, wall=wall, load=[load, end], observables=row))
    if perf.gw.sources() != d["sources"]:
        raise RuntimeError("changed inputs")
    p.with_suffix(".json").write_text(json.dumps(d, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        batch()
    elif sys.argv[1:] in (["A"], ["B"]):
        single(sys.argv[1])
    else:
        raise ValueError("unknown leg")
