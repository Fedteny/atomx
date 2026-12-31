"""Check a low-order neutral predictor separately from the bitwise ABBA."""

import argparse
import json
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.nist_continuum import fast
from docs.nist_p0 import compare
from docs.nist_response import seed
from docs.non_xas import xes


def sources():
    return fast.sources() | {
        "docs/nist_continuum/coarse.py": xes.digest(Path(__file__))
    }


def solve(n):
    z, m, c = seed.xes.PANEL[n]
    shells = seed.ke._parent(z, c)
    t = perf_counter()
    s = seed.DFSolver(
        z,
        shells,
        ns=60,
        ks=7,
        jj_configs=[seed.JJConfig(shells, 1.0)],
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
    s._convol_cache = seed.SnapshotExchangeCache(s.bsp_data)
    full = seed.setup(n, "neutral", 200, False)
    coarse = s.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160)
    full.seed_orbitals = seed.project_guess(coarse, full.bsp_data)
    s._convol_cache.release_shared_banks()
    mark = perf_counter()
    r = full.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160)
    end = perf_counter()
    if not (r.converged and coarse.converged):
        raise ArithmeticError("unconverged")
    return r, dict(
        seed_iterations=coarse.iterations,
        iterations=r.iterations,
        seed_s=mark - t,
        elapsed_s=end - t,
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        max_overlap=r.energy_components["max_same_kappa_overlap"],
        spinor_sha256=seed.breit.spinor_hash(r.orbitals_by_subshell()),
    )


def check(n):
    baseline, prior = seed.solve(n, "neutral")
    cache = fast.cp.convol.ConvolCache(baseline._bsp_data)
    cache.release_shared_banks()
    r, d = solve(n)
    raw = baseline.orbitals_by_subshell()
    other = r.orbitals_by_subshell()
    if (
        not cache.same_grid(r._bsp_data)
        or raw.keys() != other.keys()
        or r.solver_diagnostics["_nuclear_profile"]
        != baseline.solver_diagnostics["_nuclear_profile"]
        or any(raw[i][2] != other[i][2] for i in raw)
    ):
        raise ValueError("changed basis")
    distances = {}
    for s in r.subshells:
        i = s.n, s.kappa
        metric = fast.old.build_dirac_matrices(
            200, i[1], r.Z, r._bsp_data, r._nuclear_potential
        )[1]
        distances[s.label] = fast.old.orbital_distance(
            np.concatenate(raw[i][:2]), np.concatenate(other[i][:2]), metric
        )
    poles, counts, gram = fast.pt.removal_poles(r, fast.LABELS, lmax=11)
    cache.release_shared_banks()
    return dict(
        **d,
        prior=prior,
        energy_delta_Ha=r.total_energy - baseline.total_energy,
        distances=distances,
        counts={str(k): v for k, v in counts.items()},
        gram=gram,
        terms_Ha={h: asdict(poles[l]) for h, l in fast.old.old.kl.LABELS.items()},
    )


def replay(data):
    if data["sources"] != sources() or data["checks"].keys() != xes.PANEL.keys():
        raise ValueError("source or coverage")
    ref = compare.read(fast.old.old.HERE / "fast.json")["reference"]
    frozen = compare.read(compare.HERE / "complete.json")["cases"]
    drift = {}
    for n, d in data["checks"].items():
        z, _, c = xes.PANEL[n]
        if (
            d["prior"]["spinor_sha256"] != ref[n]["compact"]
            or not re.fullmatch("[a-f0-9]{64}", d["spinor_sha256"])
            or set(d["distances"]) != {x.label for x in seed.ke._parent(z, c)}
            or not all(0 <= x < 1e-7 for x in d["distances"].values())
            or not abs(d["energy_delta_Ha"]) < 1e-8
            or not all(
                0 <= x["residual"] <= 1e-9
                and 0 <= x["update"] <= 1e-8
                and 0 <= x["max_overlap"] < 1e-7
                and 0 < x["seed_s"] < x["elapsed_s"]
                for x in (d, d["prior"])
            )
        ):
            raise ValueError("wrong neutral")
        drift[n] = fast.old.old.compare_poles(d, frozen[n]["unclipped"])
    return drift


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compute", action="store_true")
    a = ap.parse_args()
    path = fast.HERE / "coarse.json"
    if a.compute:
        before = sources()
        names = tuple(reversed(xes.PANEL))
        with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
            results = dict(zip(names, pool.map(check, names), strict=True))
        if before != sources():
            raise RuntimeError("source drift")
        path.write_text(
            json.dumps(dict(sources=before, checks=results), allow_nan=False) + "\n"
        )
    print(replay(compare.read(path)))
