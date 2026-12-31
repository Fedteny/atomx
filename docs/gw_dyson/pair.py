"""Same-space two-electron test of dynamical projection and optical residues."""

import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from atomx.methods import pair_dyson as pair
from docs.nist_causal import gw
from docs.non_xas import xes

MESH = ((5, 14), (5, 12), (5, 16), (4, 14), (6, 14))
JOBS = [(z, l, n, False) for l, n in MESH for z in gw.MASSES]
JOBS += [(2, l, n, True) for l, n in MESH]


def sources():
    return gw.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (
            Path(__file__).resolve(),
            *(Path(m.__file__).resolve() for m in (pair, pair.mbpt)),
        )
    }


def run(job):
    z, l, n, tail = job
    t = perf_counter()
    r = gw.parent(z, 100)
    t1 = perf_counter()
    a = pair.build(r, lmax=l, radial=n, residual_p=tail)
    t2 = perf_counter()
    data = a.solve(8 if z == 2 else 4, audit=4 if job[:3] == (2, 5, 14) else 0)
    t3 = perf_counter()
    f = a.reference
    stamp = sha256(repr(f.keys).encode())
    for value in (f.spinors, f.energies, r._bsp_data["tp"]):
        stamp.update(value.tobytes())
    f.cache.release_shared_banks()
    return dict(
        mesh=job[:3],
        residual_p=tail,
        spinors=stamp.hexdigest(),
        dim=[len(a.ground), len(a.source), int(a.primary.sum())],
        ground=a.energy,
        ground_residual=a.ground_residual,
        ionization=a.ionization,
        removal_weight=a.removal_weight,
        seconds=[t1 - t, t2 - t1, t3 - t2, t3 - t],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **{k: v.tolist() for k, v in data.items()},
    )


def worker(item):
    path, job, src = item
    if sources() != src:
        raise ValueError("changed inputs")
    row = run(job)
    if sources() != src:
        raise ValueError("source changed during run")
    key = "-".join(map(str, job))
    (path / f"{key}.json").write_text(
        json.dumps(dict(result=row, sources=src), allow_nan=False) + "\n"
    )
    print(job, round(row["seconds"][-1], 3), row["peak_KiB"], flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    path = args.directory
    path.mkdir()
    src = sources()
    load = os.getloadavg()[0]
    t = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(worker, [(path, j, src) for j in JOBS]))
    d = dict(
        cases=rows,
        sources=src,
        affinity=sorted(os.sched_getaffinity(0)),
        wall=perf_counter() - t,
        loads=[load, os.getloadavg()[0]],
    )
    (path / "pair.json").write_text(json.dumps(d, allow_nan=False) + "\n")
