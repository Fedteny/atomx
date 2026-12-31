"""Paired whole-pipeline repetitions with no saved spinors as inputs."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from atomx.constants import HARTREE_EV
from atomx.methods.dirac_fock import DFSolver
from atomx.numerics.bspline import exchange_reuse
from atomx.properties.transitions import k_emission as ke
from atomx.properties.transitions.kl_corrections import radiative_terms
from docs.nist_next import run
from docs.nist_p0 import compare, end_to_end
from docs.nist_spin import breit, qed
from docs.non_xas import xes


class Method:
    """Fixed-grid DFSolver for the six reference calculations."""

    def __init__(self, mass):
        self.mass = mass
        self.hits = self.misses = 0

    def solve(
        self,
        Z,
        subshells,
        *,
        jj_configs,
        ns,
        tol,
        use_physics_grid,
        r_max,
        orbital_tolerance,
        max_iter,
    ):
        if use_physics_grid or ns != 120:
            raise ValueError("requires the frozen vacancy grid")
        solver = DFSolver(
            Z,
            subshells,
            ns=ns,
            ks=11,
            jj_configs=jj_configs,
            exchange="hf",
            exchange_contraction="orbital",
            include_breit=True,
            include_qed=True,
            nuclear="fermi",
            nuclear_mass_number=self.mass,
            r_max=r_max,
            core_hole_stationary=True,
            starting_potential="tfda" if Z >= 20 else None,
        )
        cache = exchange_reuse.SnapshotExchangeCache(solver.bsp_data)
        solver._convol_cache = cache
        r = solver.solve(
            tol=tol,
            max_iter=max_iter,
            orbital_tolerance=orbital_tolerance,
            damping=None,
            damping_release_residual=1e-2,
        )
        self.hits += cache.hits
        self.misses += cache.misses
        return r


def vacancy(task):
    name, hole = task
    z, mass, config = xes.PANEL[name]
    method = Method(mass)
    r, d = ke._state(z, ke._parent(z, config), hole, method, 120)
    m = breit.operators(r, hole, mass * breit.U_ME)
    d.update(radiative_terms(r))
    d["spinor_sha256"] = breit.spinor_hash(r.orbitals_by_subshell())
    return d, m, method.hits, method.misses


def solve(task):
    start = time.perf_counter()
    pair = end_to_end.solve(task) if task[1] == "neutral" else vacancy(task)
    return pair, time.perf_counter() - start


def verify_vacancy(hole, state, mag, ref, ref_mag):
    qed.validate(state, ref)
    if (mag["J2"], mag["parity"]) != breit.HOLES[hole] or mag["spinor_sha256"] != state[
        "spinor_sha256"
    ]:
        raise ValueError("angular or spinor mismatch")
    differences = [breit.check_state(state, ref), abs(state["wk_Ha"] - ref["wk_Ha"])]
    for d, old in [
        (state["se_Ha"], ref["se_Ha"]),
        (mag["delta_Ha"], ref_mag["delta_Ha"]),
        (mag["orbital_Ha"], ref_mag["orbital_Ha"]),
        (mag["csf_minus_trace_Ha"], ref_mag["csf_minus_trace_Ha"]),
    ]:
        if d.keys() != old.keys():
            raise ValueError("incomplete components")
        differences.extend(abs(v - old[k]) for k, v in d.items())
    differences.extend(
        abs(mag[k] - ref_mag[k]) for k in ("finite_Ha", "static_Ha", "zero_Ha")
    )
    if not all(x < 1e-8 for x in differences):
        raise ValueError(f"vacancy components drift {hole}, {max(differences)}")
    terms = state["terms_Ha"]
    total = (
        terms["DF"]
        + terms["Breit"]
        + terms["VP"]
        + state["se_Ha"]["shabaev"]
        + state["wk_Ha"]
        + sum(mag["delta_Ha"].values())
    )
    return total, max(differences)


def reuse(workers):
    tasks = [(n, leg) for n in reversed(xes.PANEL) for leg in ("neutral", *breit.HOLES)]
    tasks.sort(
        key=lambda t: -(xes.PANEL[t[0]][0] ** 2) * (3 if t[1] == "neutral" else 1)
    )
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        rows = dict(zip(tasks, pool.map(solve, tasks), strict=True))
    ledgers = compare.run()
    ref = compare.read(qed.HERE / "qed.json")["cases"]
    mag = compare.read(qed.HERE / "breit.json")["cases"]
    neutral = compare.read(compare.HERE / "complete.json")["cases"]
    values, stats = {}, {}
    for name in xes.PANEL:
        (shift, d), t = rows[name, "neutral"]
        if d != neutral[name]["unclipped"]:
            raise ValueError("neutral state drift")
        energies = {}
        holes = {}
        for h in breit.HOLES:
            (state, op, hits, misses), elapsed = rows[name, h]
            energies[h], delta = verify_vacancy(
                h, state, op, ref[name]["120"][h], mag[name]["120"]["states"][h]
            )
            holes[h] = dict(
                max_drift_Ha=delta,
                spinor_sha256=state["spinor_sha256"],
                hits=hits,
                misses=misses,
                wall_s=elapsed,
                residual=state["residual"],
                update=state["update"],
            )
        pair = compare.old.doublet(
            *[(energies["K"] - energies[h]) * HARTREE_EV for h in ("L2", "L3")]
        )
        v = values[name] = compare.combine(pair, shift)
        gap = max(
            abs(x - ledgers["energies_eV"]["unclipped"][name][k]) for k, x in v.items()
        )
        if not gap < 1e-6:
            raise ValueError("photon drift")
        stats[name] = dict(neutral_s=t, holes=holes, max_drift_eV=gap)
    direct = {
        name: compare.old.doublet(*(r["lines"][k]["direct_eV"] for k in xes.LINES))
        for name, r in compare.read(xes.HERE / "nist.json").items()
        if name != "Ne"
    }
    errors, metrics = compare.score(values, direct)
    return dict(
        energies_eV=values, direct_error_eV=errors, metrics=metrics, stats=stats
    )


def sources():
    return run.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in map(
            lambda m: Path(m).resolve(),
            [__file__, exchange_reuse.__file__, end_to_end.__file__, compare.__file__],
        )
    }


def measure(mode, workers):
    before = sources()
    load = os.getloadavg()[0]
    start = time.perf_counter()
    prediction = {"standard": end_to_end.run, "reuse": reuse}[mode](workers)
    if "sources" in prediction:
        del prediction["sources"]
    elapsed = time.perf_counter() - start
    if sources() != before:
        raise ValueError("source drift")
    return dict(
        mode=mode,
        workers=workers,
        sources=before,
        load1=[load, os.getloadavg()[0]],
        pipeline_s=elapsed,
        result=prediction,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("standard", "reuse"))
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    a = ap.parse_args()
    a.output.write_text(
        json.dumps(measure(a.mode, a.workers), indent=2, allow_nan=False) + "\n"
    )
