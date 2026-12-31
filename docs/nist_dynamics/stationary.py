"""Compare independent native single-hole solves with the shared updates."""

import argparse
import json
import multiprocessing as mp
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.nist_dynamics import fast, heavy
from docs.nist_p0 import compare
from docs.non_xas import xes

OUT = fast.HERE / "stationary.json"
kl = heavy.kl


def sources():
    return heavy.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [Path(__file__).resolve(), heavy.OUT]
    }


def run(job):
    n, h = job
    start = perf_counter()
    z, m, c = heavy.run.NEW[n]
    parent, method = kl._inputs(z, m, c, 120, True)
    target = [
        replace(s, occupation=s.occupation - int(s.label == kl.LABELS[h]))
        for s in parent
    ]
    a = method.solve(
        z,
        target,
        jj_configs=[kl.JJConfig(target, 1.0)],
        ns=120,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-10,
        orbital_tolerance=1e-9,
        max_iter=160,
    )
    if not a.converged:
        raise ArithmeticError(f"not stationary {job}")
    # The correction stack never changes the DC orbitals.
    b = fast.Method(m).solve(
        z,
        target,
        jj_configs=[kl.JJConfig(target, 1.0)],
        ns=120,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    ref = compare.read(heavy.OUT)["cases"][n][h]
    raw, other = a.orbitals_by_subshell(), b.orbitals_by_subshell()
    if (
        ref["spinor_sha256"] != fast.breit.spinor_hash(other)
        or not fast.prev.cp.convol.ConvolCache(a._bsp_data).same_grid(b._bsp_data)
        or a.solver_diagnostics["_nuclear_profile"] != ref["nucleus"]
        or b.solver_diagnostics["_nuclear_profile"] != ref["nucleus"]
    ):
        raise ValueError("identity")
    distances = {}
    for s in target:
        i = s.n, s.kappa
        if raw[i][2] != other[i][2] or raw[i][2] != s.occupation:
            raise ValueError("wrong vacancy")
        metric = fast.old.build_dirac_matrices(
            120, i[1], z, a._bsp_data, a._nuclear_potential
        )[1]
        distances[s.label] = fast.old.orbital_distance(
            np.concatenate(raw[i][:2]), np.concatenate(other[i][:2]), metric
        )
    return dict(
        residual=a.residual,
        update=a.solver_diagnostics["undamped_orbital_update_norm"],
        iterations=a.iterations,
        max_overlap=a.energy_components["max_same_kappa_overlap"],
        distances=distances,
        eps_Ha=a.orbital_energies,
        DF=a.correction_application.base_energy,
        Breit=a.energy_components["E_Breit"],
        spinor_sha256=fast.breit.spinor_hash(raw),
        shared_sha256=fast.breit.spinor_hash(other),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        wall_s=perf_counter() - start,
    )


def replay(data):
    ref = compare.read(heavy.OUT)
    if (
        data["sources"] != sources()
        or data["states"].keys() != heavy.run.NEW.keys()
        or heavy.replay(ref) != ref["report"]
    ):
        raise ValueError("archive drift")
    old = compare.read(heavy.REF)["cases"]
    gaps, original, distances = [], [], []
    for n, states in data["states"].items():
        if states.keys() != kl.LABELS.keys():
            raise ValueError("missing vacancy")
        for h, d in states.items():
            current = ref["cases"][n][h]
            keys = current["orbital_Ha"].keys()
            if (
                d["eps_Ha"].keys() != keys
                or d["distances"].keys() != keys
                or d["shared_sha256"] != current["spinor_sha256"]
                or not (
                    0 <= d["residual"] <= 1e-10
                    and 0 <= d["update"] <= 1e-9
                    and 0 <= d["max_overlap"] < 1e-7
                    and 0 < d["peak_KiB"] < 3 * 1024**2
                    and d["wall_s"] > 0
                )
            ):
                raise ValueError("invalid solve")
            gaps.extend(abs(d[k] - current["terms_Ha"][k]) for k in ("DF", "Breit"))
            for k, v in d["eps_Ha"].items():
                distances.append(d["distances"][k])
                gaps.append(abs(v - current["orbital_Ha"][k]))
                original.append(abs(v - old[n]["h120"][h]["orbital_Ha"][k]))
    return dict(
        drift_Ha=max(gaps),
        old_drift_Ha=max(original),
        distance=max(distances),
        passed=all(0 <= v < 1e-7 for v in distances) and all(v < 1e-8 for v in gaps),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compute", action="store_true")
    if p.parse_args().compute:
        t = perf_counter()
        before = sources()
        jobs = [(n, h) for n in reversed(heavy.run.NEW) for h in kl.LABELS]
        states = {n: {} for n in heavy.run.NEW}
        with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
            for (n, h), row in zip(jobs, pool.map(run, jobs), strict=True):
                states[n][h] = row
                print(n, h, row["iterations"], row["wall_s"], flush=True)
        data = dict(sources=before, states=states, wall_s=perf_counter() - t)
        data["report"] = replay(data)
        OUT.write_text(json.dumps(data, allow_nan=False) + "\n")
    d = compare.read(OUT)
    if replay(d) != d["report"]:
        raise ValueError("report drift")
    print(d["report"])
