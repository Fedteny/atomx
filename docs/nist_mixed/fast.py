"""Six-element performance panel. The solver never consumes an archived spinor."""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.methods import vacancy_df
from atomx.numerics.bspline import shell_exchange
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.bspline.radial_seed import project_guess
from atomx.numerics.radial_metric import orbital_distance
from docs.nist_next import speed
from docs.nist_p0 import compare
from docs.nist_response import fast as old
from docs.nist_spin import breit, qed
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
MODES = ("original", "shared", "projected")
ORDER = ("A1", "B1", "C1", "C2", "B2", "A2")


def sources():
    return old.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [Path(m.__file__).resolve() for m in (vacancy_df, shell_exchange)]
        + [Path(__file__).resolve(), old.HERE / "fast.json"]
    }


class Method:
    def __init__(self, mode, mass):
        self.mode = mode
        self.mass = mass
        self.warmup = None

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
            self.mode not in MODES[1:]
            or ns != 120
            or use_physics_grid
            or r_max != 75
            or jj_configs != [vacancy_df.JJConfig(target, 1.0)]
        ):
            raise ValueError("changed KL protocol")
        full = vacancy_df.VacancyDF(z, target, self.mass)
        if self.mode == "projected":
            start = perf_counter()
            seed = vacancy_df.VacancyDF(
                z, target, self.mass, ns=44, ks=7, corrections=False
            )
            r = seed.solve(
                tol=tol, orbital_tolerance=orbital_tolerance, max_iter=max_iter
            )
            full.seed_orbitals = project_guess(r, full.bsp_data)
            self.warmup = dict(iterations=r.iterations, wall_s=perf_counter() - start)
            seed._convol_cache.release_shared_banks()
            tol = 1e-10
        return full.solve(
            tol=tol, orbital_tolerance=orbital_tolerance, max_iter=max_iter
        )


def hole(n, h, mode):
    z, m, c = xes.PANEL[n]
    solver = speed.Method(m) if mode == "original" else Method(mode, m)
    r, d = speed.ke._state(z, speed.ke._parent(z, c), h, solver, 120)
    op = breit.operators(r, h, m * breit.U_ME)
    d.update(speed.radiative_terms(r))
    d["spinor_sha256"] = breit.spinor_hash(r.orbitals_by_subshell())
    return r, d, op, solver.warmup if mode != "original" else None


def verify_hole(n, h, state, op):
    ref = compare.read(qed.HERE / "qed.json")["cases"][n]["120"][h]
    mag = compare.read(qed.HERE / "breit.json")["cases"][n]["120"]["states"][h]
    return speed.verify_vacancy(h, state, op, ref, mag)


def match(task):
    n, h = task
    ref, orig, op, _ = hole(n, h, "original")
    energy, _ = verify_hole(n, h, orig, op)
    raw = ref.orbitals_by_subshell()
    out = {"original": dict(spinor_sha256=orig["spinor_sha256"])}
    for mode in MODES[1:]:
        r, d, op, _ = hole(n, h, mode)
        e, err = verify_hole(n, h, d, op)
        other = r.orbitals_by_subshell()
        if (
            other.keys() != raw.keys()
            or not old.cp.convol.ConvolCache(ref._bsp_data).same_grid(r._bsp_data)
            or d["nucleus"] != orig["nucleus"]
            or not abs(e - energy) < 1e-8
        ):
            raise ValueError("changed grid, nucleus or energy")
        distances = {}
        for shell in r.subshells:
            key = shell.n, shell.kappa
            if raw[key][2] != other[key][2] or raw[key][2] != shell.occupation:
                raise ValueError("changed hole")
            _, s = build_dirac_matrices(
                120, shell.kappa, r.Z, r._bsp_data, r._nuclear_potential
            )
            x = orbital_distance(
                np.concatenate(raw[key][:2]), np.concatenate(other[key][:2]), s
            )
            if not 0 <= x < 1e-7:
                raise ArithmeticError(f"changed {key} {x}")
            distances[shell.label] = x
        out[mode] = dict(
            spinor_sha256=d["spinor_sha256"],
            distances=distances,
            energy_delta_Ha=e - energy,
            max_drift_Ha=err,
        )
    return out


def worker(task):
    n, h, mode = task
    start = perf_counter()
    if h == "neutral":
        d, info = old.neutral(n, "compact")
        row = dict(**info, gram=d["gram"], counts=d["counts"], terms_Ha=d["terms_Ha"])
    else:
        _, d, op, warm = hole(n, h, mode)
        row = dict(state=d, op=op, warmup=warm)
    row["wall_s"] = perf_counter() - start
    return row


def score(states):
    if states.keys() != xes.PANEL.keys():
        raise ValueError("missing element")
    baseline = compare.run()["energies_eV"]["unclipped"]
    frozen = compare.read(compare.HERE / "complete.json")["cases"]
    ref = compare.read(old.HERE / "fast.json")["reference"]
    pred = {}
    drift = {}
    for n, s in states.items():
        if set(s) != {"neutral", *breit.HOLES}:
            raise ValueError("missing state")
        d = s["neutral"]
        if (
            d["spinor_sha256"] != ref[n]["compact"]
            or not 0 <= d["residual"] <= 1e-9
            or not 0 <= d["update"] <= 1e-8
            or not 0 <= d["max_overlap"] < 1e-7
        ):
            raise ValueError("different neutral field")
        terms = old.compare_poles(d, frozen[n]["unclipped"])
        e = {}
        errs = {}
        for h in breit.HOLES:
            row = s[h]
            e[h], errs[h] = verify_hole(n, h, row["state"], row["op"])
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


def compute(job, workers):
    tasks = [(n, h) for n in reversed(xes.PANEL) for h in ("neutral", *breit.HOLES)]
    tasks.sort(
        key=lambda t: -(xes.PANEL[t[0]][0] ** 2) * (3 if t[1] == "neutral" else 1)
    )
    if job == "match":
        tasks = [t for t in tasks if t[1] != "neutral"]
    elif workers != 4:
        raise ValueError("fixed four-worker timing")
    rows = {n: {} for n in xes.PANEL}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        data = (
            pool.map(match, tasks)
            if job == "match"
            else pool.map(
                worker, [(n, h, MODES["ABC".index(job[0])]) for n, h in tasks]
            )
        )
        for (n, h), d in zip(tasks, data, strict=True):
            rows[n][h] = d
    return dict(states=rows, report=None if job == "match" else score(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", choices=(*ORDER, "match"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    a = ap.parse_args()
    before = sources()
    load = os.getloadavg()[0]
    t = perf_counter()
    row = compute(a.job, a.workers)
    row.update(
        job=a.job,
        workers=a.workers,
        affinity=sorted(os.sched_getaffinity(0)),
        sources=before,
        load1=[load, os.getloadavg()[0]],
        pipeline_s=perf_counter() - t,
    )
    if before != sources():
        raise RuntimeError("source drift")
    (a.folder / f"{a.job}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
