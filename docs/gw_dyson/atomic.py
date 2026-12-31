"""Unfitted full-radial matrix Dyson and matched one-boson neutral response."""

import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from atomx.methods import dyson_spinor as ds
from docs.nist_causal import gw
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
JOBS = [(z, n, l) for n, l in gw.MESH for z in gw.MASSES]


def sources():
    return gw.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (Path(__file__).resolve(), Path(ds.__file__).resolve())
    }


def spectrum(mode, keep=False):
    rows = mode.lowest(4)
    data = asdict(rows)
    signed = sha256(rows.x.tobytes() + rows.y.tobytes()).hexdigest()
    if not keep:
        del data["x"], data["y"]
    return {k: v.tolist() for k, v in data.items()} | dict(
        amplitudes=signed,
        fsum=mode.fsum,
        alpha=mode.alpha(0.0),
        aux=sum(len(t.poles) for _, t in mode.sectors),
    )


def run(job):
    z, n, l = job
    t = perf_counter()
    r = gw.parent(z, n)
    f = ds.gw.reference(r, lmax=l)
    stamp = sha256(repr(f.keys).encode())
    for value in (f.spinors, f.energies, r._bsp_data["tp"]):
        stamp.update(value.tobytes())
    t1 = perf_counter()
    g = ds.dyson(f, -1)
    eps = f.energies[0]
    pole = g.root(0, (1.12 * eps, 0.88 * eps))
    x = pole.amplitude
    metric = g.charge(pole.energy, pole.energy)
    ward = abs(x @ metric @ x - 1)
    if not 0 < pole.weight <= 1 or ward > 1e-9:
        raise ArithmeticError("invalid residue")
    charged = dict(
        energy=pole.energy,
        weight=pole.weight,
        overlap=x[0] ** 2,
        residual=pole.residual,
        ward=ward,
        dim=len(g.indices),
        aux=sum(len(t.poles) for t in g.blocks),
    )
    del g
    t2 = perf_counter()
    response = ds.helium_response(f)
    t3 = perf_counter()
    bare = spectrum(response.separate)
    t4 = perf_counter()
    joint = spectrum(response.coherent, job == (2, 100, 5))
    t5 = perf_counter()
    f.cache.release_shared_banks()
    return dict(
        mesh=job,
        spinors=stamp.hexdigest(),
        gram=f.gram,
        charged=charged,
        separate=bare,
        coherent=joint,
        seconds=[t1 - t, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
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
    (path / "atomic.json").write_text(json.dumps(d, allow_nan=False) + "\n")
