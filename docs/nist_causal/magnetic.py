"""Run signed transverse two-vertex diagrams on complete positive roots."""

import argparse
import json
import multiprocessing as mp
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from atomx.corrections import dbsr_breit
from atomx.methods import transverse_poles as tp
from docs.nist_next import run
from docs.nist_poles import blind, fast
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
PANEL = {n: v for n, v in (run.ALL | blind.PANEL).items() if n != "Ne"}
GRIDS = ((200, 11), (160, 11), (200, 13))


def sources():
    return (
        blind.sources()
        | fast.sources()
        | {
            str(p.relative_to(xes.ROOT)): xes.digest(p)
            for p in (
                Path(__file__).resolve(),
                Path(tp.__file__).resolve(),
                Path(dbsr_breit.__file__).resolve(),
            )
        }
    )


def solve(name, ns):
    z, m, c = PANEL[name]
    old = fast.previous
    target = run.kl.ke._parent(z, c)
    full = old.shared_df.SharedDF(z, target, m, ns=ns, corrections=False)
    small = old.seed.DFSolver(
        z,
        target,
        ns=60,
        ks=7,
        jj_configs=[run.kl.JJConfig(target, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        include_breit=False,
        include_qed=False,
        nuclear="fermi",
        nuclear_mass_number=m,
        r_max=75.0,
        core_hole_stationary=True,
        starting_potential="tfda" if z >= 20 else None,
    )
    small._convol_cache = old.shared_df.EqualGridCache(small.bsp_data)
    kwargs = (
        {} if name in xes.PANEL else dict(damping=0.5, damping_release_residual=1e-9)
    )
    a = small.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160, **kwargs)
    if not a.converged:
        raise ArithmeticError("seed failed")
    full.seed_orbitals = old.seed.project_guess(a, full.bsp_data)
    small._convol_cache.release_shared_banks()
    r = full.solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    if not r.converged:
        raise ArithmeticError("DHF failed")
    return r


def compute(job):
    name, ns, lmax = job
    start = perf_counter()
    r = solve(name, ns)
    stamp = perf_counter()
    poles, counts, gram = tp.removal_poles(r, fast.LABELS, lmax=lmax)
    end = perf_counter()
    row = dict(
        spinor=fast.previous.breit.spinor_hash(r.orbitals_by_subshell()),
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        equation=r.solver_diagnostics["relative_equation_residual"],
        energy_Ha=r.total_energy,
        gram=gram,
        counts={str(k): v for k, v in counts.items()},
        terms={
            str(sign): {h: asdict(v[label]) for h, label in run.kl.LABELS.items()}
            for sign, v in poles.items()
        },
        scf_s=stamp - start,
        diagram_s=end - stamp,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    tp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    return row


def worker(args):
    directory, job = args
    name, ns, lmax = job
    before = sources()
    row = compute(job)
    if sources() != before:
        raise RuntimeError("changed sources")
    record = dict(sources=before, job=job, result=row)
    (directory / f"{name}-{ns}-{lmax}.json").write_text(
        json.dumps(record, allow_nan=False) + "\n"
    )
    print(job, row["diagram_s"], row["peak_KiB"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    args.directory.mkdir()
    jobs = [(args.directory, (n, *g)) for g in GRIDS for n in reversed(PANEL)]
    start = perf_counter()
    load = os.getloadavg()[0]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(worker, jobs))
    (args.directory / "run.json").write_text(
        json.dumps(
            dict(
                load=[load, os.getloadavg()[0]],
                wall_s=perf_counter() - start,
                affinity=sorted(os.sched_getaffinity(0)),
            )
        )
        + "\n"
    )
