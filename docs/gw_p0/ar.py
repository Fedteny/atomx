"""Unshifted matched 1s² → 1s np controls and external predictions, in Ha."""

import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import CODATA
from atomx.corrections import dbsr_breit, qed, recoil, specific_recoil
from atomx.corrections.qedmod import fse, shabaev, wk
from atomx.data import fse_tables
from atomx.methods import pair_relativistic as pr
from docs.gw_dyson import pair
from docs.nist_causal import gw
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
HOLDOUT = {14: 28, 22: 48, 26: 56}
MASSES = gw.MASSES | HOLDOUT
JOBS = [(z, 5, 14) for z in (18, *HOLDOUT, *tuple(gw.MASSES)[:-1])]
JOBS.extend((18, l, n) for l, n in pair.MESH[1:])


def sources():
    return pair.sources() | {
        str(path.relative_to(xes.ROOT)): xes.digest(path)
        for path in (
            Path(__file__).resolve(),
            *(
                Path(m.__file__).resolve()
                for m in (
                    pr,
                    pr.trans,
                    dbsr_breit,
                    qed,
                    recoil,
                    specific_recoil,
                    shabaev,
                    fse,
                    fse_tables,
                    wk,
                )
            ),
        )
    }


def parent(z, ns=100):
    if z not in HOLDOUT:
        return gw.parent(z, ns)
    s = [gw.Subshell(n=1, kappa=-1, occupation=2)]
    return gw.DFSolver(
        z,
        s,
        ns=ns,
        ks=11,
        jj_configs=[gw.JJConfig(s, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        nuclear="fermi",
        nuclear_mass_number=MASSES[z],
        r_max=75.0,
        core_hole_stationary=True,
        include_breit=False,
        include_qed=False,
    ).solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)


def run(job, *, tile=6):
    z, l, n = job
    mass = MASSES[z] * CODATA["2022"]["_amu"] / CODATA["2022"]["_me"] - z
    se = "shabaev" if z >= 3 else "shabaev_local"
    t = perf_counter()
    cpu = process_time()
    r = parent(z)
    t1 = perf_counter()
    f, data = pr.solve(
        r, nuclear_mass_me=mass, lmax=l, radial=n, se_method=se, tile=tile
    )
    wall, cpu = perf_counter() - t, process_time() - cpu
    stamp = sha256(repr(f.keys).encode())
    for value in (f.spinors, f.energies, r._bsp_data["tp"]):
        stamp.update(value.tobytes())
    for stage in data.values():
        stage["split"] = np.diff(stage["omega"])[::2]
    return dict(
        mesh=job,
        spinors=stamp.hexdigest(),
        A=MASSES[z],
        mass_me=mass,
        se=se,
        tile=tile,
        profile=r.solver_diagnostics["_nuclear_profile"],
        holdout=z in HOLDOUT,
        stages={
            k: {q: np.asarray(x).tolist() for q, x in s.items()}
            for k, s in data.items()
        },
        seconds=wall,
        dhf_seconds=t1 - t,
        cpu_seconds=cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def worker(item):
    path, job, src = item
    if src != sources():
        raise RuntimeError("source changed")
    row = run(job)
    if src != sources():
        raise RuntimeError("source changed during solve")
    (path / ("-".join(map(str, job)) + ".json")).write_text(
        json.dumps(row, allow_nan=False) + "\n"
    )
    print(job, round(row["seconds"], 3), row["peak_KiB"], flush=True)
    return row


def batch(path):
    path.mkdir()
    src = sources()
    (path / "sources.json").write_text(json.dumps(src, allow_nan=False) + "\n")
    t = perf_counter()
    loads = [os.getloadavg()[0]]
    with ProcessPoolExecutor(5) as pool:
        cases = list(pool.map(worker, [(path, j, src) for j in JOBS]))
    loads.append(os.getloadavg()[0])
    d = dict(
        cases=cases,
        sources=src,
        affinity=sorted(os.sched_getaffinity(0)),
        loads=loads,
        wall=perf_counter() - t,
    )
    (path / "ar.json").write_text(json.dumps(d, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    batch(p.parse_args().directory)
