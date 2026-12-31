"""Resolve radial and angular sensitivity of the neutral pole correction."""

import json
import multiprocessing as mp
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from docs.nist_dynamics import fast as old
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.nist_poles import blind, fast
from docs.non_xas import xes

OUT = blind.HERE / "refine.json"
SIZES = (200, 160, 240)


def sources():
    return (
        blind.sources()
        | fast.sources()
        | {
            str(p.relative_to(xes.ROOT)): xes.digest(p)
            for p in (blind.RAW, Path(__file__).resolve())
        }
    )


def worker(job):
    n, ns = job
    t = perf_counter()
    z, m, c = blind.PANEL[n]
    target = run.kl.ke._parent(z, c)
    full = old.shared_df.SharedDF(z, target, m, ns=ns, corrections=False)
    predictor = old.seed.DFSolver(
        z,
        target,
        ns=60,
        ks=7,
        jj_configs=[run.kl.JJConfig(target, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        nuclear="fermi",
        nuclear_mass_number=m,
        r_max=75.0,
        core_hole_stationary=True,
        starting_potential="tfda",
    )
    predictor._convol_cache = old.shared_df.EqualGridCache(predictor.bsp_data)
    initial = predictor.solve(
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
        damping=0.5,
        damping_release_residual=1e-9,
    )
    full.seed_orbitals = old.seed.project_guess(initial, full.bsp_data)
    predictor._convol_cache.release_shared_banks()
    r = full.solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    row = dict(
        spinor_sha256=old.breit.spinor_hash(r.orbitals_by_subshell()),
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        energy_Ha=r.total_energy,
        iterations=r.iterations,
        corrections={},
    )
    for l in (11, 12, 13) if ns == 200 else (11,):
        t0 = perf_counter()
        poles, counts, gram = fast.pp.removal_poles(r, fast.LABELS, lmax=l)
        row["corrections"][str(l)] = dict(
            gram=gram,
            counts={str(k): v for k, v in counts.items()},
            terms_Ha={h: asdict(poles[o]) for h, o in run.kl.LABELS.items()},
            wall_s=perf_counter() - t0,
        )
    fast.pp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    print(job, perf_counter() - t, flush=True)
    return row | dict(
        wall_s=perf_counter() - t,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def replay(data):
    if data["sources"] != sources() or data["cases"].keys() != blind.PANEL.keys():
        raise ValueError("changed inputs")
    base = compare.read(blind.RAW)["cases"]
    result = {}
    for n, rows in data["cases"].items():
        ref = base[n]["neutral"]
        if (
            set(rows) != set(map(str, SIZES))
            or rows["200"]["spinor_sha256"] != ref["spinor_sha256"]
        ):
            raise ValueError("changed spinors")
        values = {}
        for size, row in rows.items():
            hold.state(row, blind.PANEL[n][1])
            if (
                row["nucleus"] != ref["nucleus"]
                or not 0 < row["peak_KiB"] < 3 * 1024**2
            ):
                raise ValueError("changed nucleus or memory")
            for l, case in row["corrections"].items():
                if not 0 <= case["gram"] < 1e-7 or set(map(int, case["counts"])) != set(
                    range(-int(l) - 1, int(l) + 1)
                ) - {0}:
                    raise ValueError("basis or metric")
                values[size + "_" + l] = compare.parts(case)
        keys = ("beyond_spherical", "particle", "closed", "open_pv", "scalar")
        change = {
            i + "-" + j: {
                k: compare.combine(values[j][k], values[i][k], -1) for k in keys
            }
            for i, j in [
                ("160_11", "200_11"),
                ("200_11", "240_11"),
                ("200_11", "200_12"),
                ("200_12", "200_13"),
            ]
        }
        result[n] = dict(
            drift_Ha=old.old.old.compare_poles(rows["200"]["corrections"]["11"], ref),
            increments_eV=change,
            stable=all(
                abs(y) < 0.01
                for dx in change.values()
                for y in dx["beyond_spherical"].values()
            ),
        )
    return result


if __name__ == "__main__":
    t = perf_counter()
    before = sources()
    jobs = [(n, size) for size in SIZES for n in blind.PANEL]
    cases = {n: {} for n in blind.PANEL}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        for (n, size), row in zip(jobs, pool.map(worker, jobs), strict=True):
            cases[n][str(size)] = row
    data = dict(sources=before, cases=cases, wall_s=perf_counter() - t)
    data["report"] = replay(data)
    OUT.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
