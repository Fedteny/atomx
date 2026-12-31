"""ABBA of independent complete KL panels, with a separate spinor match."""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.methods import shared_df
from docs.nist_continuum import fast as prev
from docs.nist_mixed import fast as old
from docs.nist_p0 import compare
from docs.nist_response import seed
from docs.nist_spin import breit
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
ORDER = prev.ORDER


def sources():
    return prev.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [
            Path(m).resolve()
            for m in (
                __file__,
                shared_df.__file__,
                shared_df.da.__file__,
                shared_df.df.__file__,
                shared_df.convol.__file__,
            )
        ]
    }


class Method:
    def __init__(self, mass):
        self.mass = mass

    def solve(
        self,
        z,
        target,
        *,
        jj_configs,
        ns,
        use_physics_grid,
        r_max,
        tol,
        orbital_tolerance,
        max_iter,
    ):
        if (
            use_physics_grid
            or r_max != 75.0
            or jj_configs != [seed.JJConfig(target, 1.0)]
            or ns not in (120, 200)
        ):
            raise ValueError("changed DF protocol")
        t = perf_counter()
        full = shared_df.SharedDF(z, target, self.mass, ns=ns, corrections=ns == 120)
        if ns == 120:
            small = old.vacancy_df.VacancyDF(
                z, target, self.mass, ns=44, ks=7, corrections=False
            )
        else:
            small = seed.DFSolver(
                z,
                target,
                ns=60,
                ks=7,
                jj_configs=jj_configs,
                exchange="hf",
                exchange_contraction="orbital",
                include_breit=False,
                include_qed=False,
                nuclear="fermi",
                nuclear_mass_number=self.mass,
                r_max=75.0,
                core_hole_stationary=True,
                starting_potential="tfda" if z >= 20 else None,
            )
        small._convol_cache = shared_df.EqualGridCache(small.bsp_data)
        a = small.solve(tol=tol, orbital_tolerance=orbital_tolerance, max_iter=max_iter)
        full.seed_orbitals = seed.project_guess(a, full.bsp_data)
        small._convol_cache.release_shared_banks()
        self.warmup = dict(iterations=a.iterations, wall_s=perf_counter() - t)
        r = full.solve(
            tol=tol * 0.1, orbital_tolerance=orbital_tolerance, max_iter=max_iter
        )
        if not r.converged:
            raise ValueError("not converged")
        return r


def solve(n, h):
    z, m, c = xes.PANEL[n]
    method = Method(m)
    target = seed.ke._parent(z, c)
    t = perf_counter()
    if h == "neutral":
        r = method.solve(
            z,
            target,
            jj_configs=[seed.JJConfig(target, 1.0)],
            ns=200,
            use_physics_grid=False,
            r_max=75.0,
            tol=1e-9,
            orbital_tolerance=1e-8,
            max_iter=160,
        )
        state = dict(
            iterations=r.iterations,
            residual=r.residual,
            update=r.solver_diagnostics["undamped_orbital_update_norm"],
            max_overlap=r.energy_components["max_same_kappa_overlap"],
            seed_s=method.warmup["wall_s"],
            seed_iterations=method.warmup["iterations"],
            scf_s=perf_counter() - t,
        )
        row = state
    else:
        r, state = seed.ke._state(z, target, h, method, 120)
        op = breit.operators(r, h, m * breit.U_ME)
        state.update(old.speed.radiative_terms(r))
        row = dict(state=state, op=op, warmup=method.warmup)
    state["spinor_sha256"] = breit.spinor_hash(r.orbitals_by_subshell())
    for key in (
        "factorizations",
        "relative_equation_residual",
        "applied_orbital_update_norm",
    ):
        state[key] = r.solver_diagnostics[key]
    return r, row


def match(task):
    n, h = task
    if h == "neutral":
        ref, a = seed.solve(n, h)
    else:
        ref, a, op, _ = old.hole(n, h, "projected")
        old.verify_hole(n, h, a, op)
    r, b = solve(n, h)
    if h != "neutral":
        old.verify_hole(n, h, b["state"], b["op"])
        b = b["state"]
    raw, other = ref.orbitals_by_subshell(), r.orbitals_by_subshell()
    if (
        not prev.cp.convol.ConvolCache(ref._bsp_data).same_grid(r._bsp_data)
        or ref.solver_diagnostics["_nuclear_profile"]
        != r.solver_diagnostics["_nuclear_profile"]
        or raw.keys() != other.keys()
    ):
        raise ValueError("changed grid or nucleus")
    distances = {}
    energies = {}
    for s in r.subshells:
        i = s.n, s.kappa
        if raw[i][2] != other[i][2] or raw[i][2] != s.occupation:
            raise ValueError("changed occupation")
        metric = old.build_dirac_matrices(
            r._bsp_data["ns"], i[1], r.Z, r._bsp_data, r._nuclear_potential
        )[1]
        distances[s.label] = old.orbital_distance(
            np.concatenate(raw[i][:2]), np.concatenate(other[i][:2]), metric
        )
        energies[s.label] = r.orbital_energies[s.label] - ref.orbital_energies[s.label]
    prev.cp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    return dict(
        A=a["spinor_sha256"],
        B=b["spinor_sha256"],
        distances=distances,
        orbital_deltas_Ha=energies,
        total_Ha=r.total_energy - ref.total_energy,
        equation=b["relative_equation_residual"],
    )


def worker(task):
    n, h, mode = task
    if mode == "A":
        return prev.worker((n, h, "B"))
    start = perf_counter()
    r, row = solve(n, h)
    if h == "neutral":
        t = perf_counter()
        poles, counts, gram = prev.pt.removal_poles(r, prev.LABELS, lmax=11)
        row.update(
            poles_s=perf_counter() - t,
            gram=gram,
            counts={str(k): v for k, v in counts.items()},
            terms_Ha={h: asdict(poles[l]) for h, l in old.old.kl.LABELS.items()},
        )
        prev.cp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    row["wall_s"] = perf_counter() - start
    return row


def score(states):
    if states.keys() != xes.PANEL.keys():
        raise ValueError("missing element")
    baseline = compare.run()["energies_eV"]["unclipped"]
    frozen = compare.read(compare.HERE / "complete.json")["cases"]
    pred = {}
    drift = {}
    for n, s in states.items():
        if set(s) != {"neutral", *breit.HOLES}:
            raise ValueError("missing state")
        d = s["neutral"]
        if (
            not 0 <= d["residual"] <= 1e-9
            or not 0 <= d["update"] <= 1e-8
            or not 0 <= d["max_overlap"] < 1e-7
        ):
            raise ValueError("different neutral field")
        terms = old.old.compare_poles(d, frozen[n]["unclipped"])
        e = {}
        errs = {}
        for h in breit.HOLES:
            row = s[h]
            e[h], errs[h] = old.verify_hole(n, h, row["state"], row["op"])
        bare = compare.old.doublet(
            *[(e["K"] - e[k]) * HARTREE_EV for k in ("L2", "L3")]
        )
        p = pred[n] = compare.combine(bare, compare.parts(d)["beyond_spherical"])
        diff = max(abs(v - baseline[n][k]) for k, v in p.items())
        if not diff < 1e-6:
            raise ValueError("photon energy drift")
        drift[n] = dict(holes_Ha=errs, terms_Ha=terms, photon_eV=diff)
    direct = {
        n: compare.old.doublet(*(row["lines"][k]["direct_eV"] for k in xes.LINES))
        for n, row in compare.read(xes.HERE / "nist.json").items()
        if n != "Ne"
    }
    errors, metrics = compare.score(pred, direct)
    return dict(predictions_eV=pred, drift=drift, errors_eV=errors, metrics=metrics)


def compute(job):
    tasks = [(n, h) for n in reversed(xes.PANEL) for h in ("neutral", *breit.HOLES)]
    tasks.sort(
        key=lambda t: -(xes.PANEL[t[0]][0] ** 2) * (3 if t[1] == "neutral" else 1)
    )
    states = {n: {} for n in xes.PANEL}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        data = (
            pool.map(match, tasks)
            if job == "match"
            else pool.map(worker, [(n, h, job[0]) for n, h in tasks])
        )
        for (n, h), row in zip(tasks, data, strict=True):
            states[n][h] = row
    return dict(states=states, report=None if job == "match" else score(states))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", choices=(*ORDER, "match"))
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
