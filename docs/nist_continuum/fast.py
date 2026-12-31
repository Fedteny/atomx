"""ABBA of complete 24-state runs. Checks are independent, untimed jobs."""

import argparse
import json
import multiprocessing as mp
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.methods import neutral_df
from atomx.methods import pair_transform as pt
from docs.nist_mixed import fast as old
from docs.nist_spin import breit
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
ORDER = ("A1", "B1", "B2", "A2")
cp = pt.cp
LABELS = old.old.LABELS


def sources():
    return old.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [
            Path(m).resolve() for m in (__file__, pt.__file__, neutral_df.__file__)
        ]
        + [old.HERE / "retest.json"]
    }


def check(n):
    """Use one DF solution for both angular block and double virtual comparisons."""
    r, d = old.old.seed.solve(n, "neutral")
    cache = cp.convol.ConvolCache(r._bsp_data)
    shells, stacks, gram = cp.virtual_basis(r, 11, cache)
    left = cp.mbpt._build_closed_shell_focks(
        r, list(stacks), cache=cache, potential_mode="VN", factored_exchange=True
    )
    right = neutral_df.fields(
        r.Z, r._nuclear_potential, list(shells.values()), list(stacks), cache
    )
    differences = {}
    for k, (h, s) in left.items():
        a, b = right[k]
        if not np.array_equal(s, b):
            raise ValueError("changed overlap")
        differences[str(k)] = float(np.max(abs(a - h)))
    del left, right
    runs = []
    for method in (cp, pt, pt, cp):
        t = perf_counter()
        sums = method.particles(LABELS, shells, stacks, cache)
        runs.append(dict(wall_s=perf_counter() - t, particle_Ha=sums))
    cache.release_shared_banks()
    return dict(
        **d,
        gram=gram,
        field_Ha=differences,
        runs=runs,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def worker(task):
    n, h, variant = task
    if h != "neutral" or variant == "A":
        return old.worker((n, h, "projected"))
    start = perf_counter()
    r, d = old.old.seed.solve(n, "neutral")
    mark = perf_counter()
    poles, counts, gram = pt.removal_poles(r, LABELS, lmax=11)
    end = perf_counter()
    cp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    return dict(
        **d,
        scf_s=mark - start,
        poles_s=end - mark,
        gram=gram,
        counts={str(k): v for k, v in counts.items()},
        terms_Ha={h: asdict(poles[l]) for h, l in old.old.kl.LABELS.items()},
        wall_s=perf_counter() - start,
    )


def compute(job):
    tasks = [(n, h) for n in reversed(xes.PANEL) for h in ("neutral", *breit.HOLES)]
    tasks.sort(
        key=lambda t: -(xes.PANEL[t[0]][0] ** 2) * (3 if t[1] == "neutral" else 1)
    )
    states = {n: {} for n in xes.PANEL}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        if job == "check":
            names = tuple(reversed(xes.PANEL))
            return dict(checks=dict(zip(names, pool.map(check, names), strict=True)))
        data = pool.map(worker, [(n, h, job[0]) for n, h in tasks])
        for (n, h), row in zip(tasks, data, strict=True):
            states[n][h] = row
    return dict(states=states, report=old.score(states))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", choices=(*ORDER, "check"))
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    before = sources()
    load = os.getloadavg()[0]
    t = perf_counter()
    row = compute(a.job)
    row.update(
        job=a.job,
        workers=4,
        affinity=sorted(os.sched_getaffinity(0)),
        sources=before,
        load1=[load, os.getloadavg()[0]],
        pipeline_s=perf_counter() - t,
    )
    if before != sources():
        raise RuntimeError("source drift")
    (a.folder / f"{a.job}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
