"""Independent large-space Ar convergence checks, serial up to 8 GiB."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from docs.gw_feedback import radial

HERE = radial.HERE
JOBS = ((10, 18), (9, 18), (10, 16))


def sources():
    path = Path(__file__).resolve()
    return radial.sources() | {
        str(path.relative_to(HERE.parents[1])): radial.ar.xes.digest(path)
    }


def run():
    src = sources()
    cases = []
    mass = 40 * radial.CODATA["2022"]["_amu"] / radial.CODATA["2022"]["_me"] - 18
    for lmax, rank in JOBS:
        start = time.perf_counter()
        ref = radial.parent(18, 100)
        out = radial.natural.solve(
            ref,
            nuclear_mass_me=mass,
            lmax=lmax,
            radial=rank,
            fused=True,
            residual_p=True,
            max_bytes=8 * 2**30,
        )
        elapsed = time.perf_counter() - start
        if sources() != src:
            raise ValueError("source drift")
        for stage in out.stages.values():
            if (
                stage["residual"] >= 1e-7
                or min(stage["omega"]) <= 0
                or any(stage["strength"][i] <= stage["strength"][i - 1] for i in (1, 3))
            ):
                raise ArithmeticError("unresolved state")
        cases.append(
            dict(
                mesh=[18, 100, lmax, rank],
                mass_me=mass,
                stages={
                    name: {k: np.asarray(v).tolist() for k, v in stage.items()}
                    for name, stage in out.stages.items()
                },
                seconds=elapsed,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
        print(
            lmax,
            rank,
            elapsed,
            np.asarray(out.stages["qed"]["omega"]) * radial.HARTREE_EV,
            flush=True,
        )
        del out, ref
    return dict(sources=src, cases=cases, affinity=sorted(os.sched_getaffinity(0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open("x") as f:
        f.write(json.dumps(result, allow_nan=False) + "\n")
