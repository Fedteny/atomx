"""Joint 1s² / 1s np natural-orbital convergence controls, in Hartree."""

import argparse
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import CODATA, HARTREE_EV
from atomx.methods import pair_refinement as natural
from docs.gw_p0 import ar
from docs.nist_causal import gw

HERE = Path(__file__).resolve().parent
NEW = {19: 39, 21: 45, 23: 51, 24: 52, 28: 58, 36: 84}
MASSES = ar.MASSES | NEW
CYCLE = (18, 100, 5, 14)
PANELS = {
    "free_new": [(z, 100, 5, 14) for z in NEW],
    "free_base": [(z, 100, 5, 14) for z in (18, 22, 26, 14, *tuple(gw.MASSES)[:-1])],
    "higher": [(18, 100, l, 14) for l in (8, 9, 10)],
    "cross": [(18, 100, 7, 18)],
    "new": [(z, 100, 5, 14) for z in NEW],
    "base": [(z, 100, 5, 14) for z in (18, 22, 26, 14, *tuple(gw.MASSES)[:-1])],
    "radial": [(18, 100, 5, n) for n in (18, 16, 12, 10)],
    "angular": [(18, 100, l, 14) for l in (4, 6, 7)],
    "spline": [(18, ns, 5, 14) for ns in (120, 140)],
}


def sources():
    return ar.sources() | {
        str(p.relative_to(ar.xes.ROOT)): ar.xes.digest(p)
        for p in (Path(__file__).resolve(), Path(natural.__file__).resolve())
    }


def parent(z, ns):
    if z not in NEW:
        return ar.parent(z, ns)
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


def run(job, fused=True, *, residual_p=True):
    z, ns, l, n = job
    mass = MASSES[z] * CODATA["2022"]["_amu"] / CODATA["2022"]["_me"] - z
    load = os.getloadavg()[0]
    cpu = process_time()
    t = perf_counter()
    r = parent(z, ns)
    t1 = perf_counter()
    out = natural.solve(
        r,
        nuclear_mass_me=mass,
        lmax=l,
        radial=n,
        fused=fused,
        residual_p=residual_p,
        max_bytes=5 * 2**30 if l >= 7 else 2**31,
    )
    wall = perf_counter() - t
    cpu = process_time() - cpu
    ref = out.reference
    stamp = sha256(repr(ref.keys).encode())
    for v in (ref.spinors, ref.energies, r._bsp_data["tp"]):
        stamp.update(v.tobytes())
    projected = stamp.copy()
    for k, v in out.spinors.items():
        projected.update(str(k).encode())
        projected.update(v.tobytes())
    for state in out.stages.values():
        state["split"] = np.diff(state["omega"])[::2]
        if (
            state["residual"] >= 1e-7
            or min(state["omega"]) <= 0
            or any(state["strength"][i] <= state["strength"][i - 1] for i in (1, 3))
        ):
            raise ArithmeticError(f"unresolved doublet or residual, {job}")
    return dict(
        mesh=job,
        A=MASSES[z],
        mass_me=mass,
        residual_p=residual_p,
        fused=fused,
        profile=r.solver_diagnostics["_nuclear_profile"],
        parent=stamp.hexdigest(),
        projected=projected.hexdigest(),
        discarded=out.discarded_norms,
        stages={
            name: {k: np.asarray(v).tolist() for k, v in state.items()}
            for name, state in out.stages.items()
        },
        seconds=wall,
        cpu=cpu,
        dhf=t1 - t,
        loads=[load, os.getloadavg()[0]],
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def worker(task):
    job, src, tag = task
    if src != sources():
        raise RuntimeError("source drift")
    row = run(job, residual_p=not tag.startswith("free_"))
    if src != sources():
        raise RuntimeError("source drift")
    print(
        job,
        round(row["seconds"], 2),
        row["rss_kib"],
        np.array(row["stages"]["qed"]["omega"]) * HARTREE_EV,
        flush=True,
    )
    return row


def batch(tag, workers):
    if not 1 <= workers <= 4:
        raise ValueError("use 1–4 workers")
    if tag in ("higher", "cross") and workers > 1:
        raise ValueError("run large sectors serially")
    src = sources()
    jobs = PANELS[tag]
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(worker, [(job, src, tag) for job in jobs]))
    return dict(
        sources=src,
        tag=tag,
        workers=workers,
        affinity=sorted(os.sched_getaffinity(0)),
        cases=rows,
        wall=perf_counter() - start,
    )


def benchmark():
    src = sources()
    for fused in (True, False):
        run((18, 100, 1, 7), fused)
    rows = []
    for fused in (False, True, True, False):
        row = run(CYCLE, fused)
        print(fused, row["seconds"], row["cpu"], row["loads"], flush=True)
        rows.append(row)
    if src != sources() or any(r["projected"] != rows[0]["projected"] for r in rows):
        raise RuntimeError("basis or source drift")
    error = max(
        float(np.max(abs(np.array(v) - rows[0]["stages"][stage][k])))
        for r in rows
        for stage, data in r["stages"].items()
        for k, v in data.items()
        if k != "residual"
    )
    if error >= 1e-9:
        raise ArithmeticError("mismatched contractions")
    passed = all(max(r["loads"]) < 16 and r["cpu"] / r["seconds"] > 0.95 for r in rows)
    return dict(
        sources=src,
        tag="bench",
        affinity=sorted(os.sched_getaffinity(0)),
        cases=rows,
        max_error=error,
        guard=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=[*PANELS, "bench"])
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    d = benchmark() if args.panel == "bench" else batch(args.panel, args.workers)
    with args.path.open("x") as out:
        out.write(json.dumps(d, allow_nan=False) + "\n")
