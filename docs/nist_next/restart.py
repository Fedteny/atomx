"""Same V^N problem with damped initial iteration for the Pd neutral controls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from docs.nist_next import run
from docs.non_xas import xes


def sources():
    p = Path(__file__).resolve()
    return run.sources() | {str(p.relative_to(xes.ROOT)): xes.digest(p)}


def calculate(task):
    ns, limits = run.TASKS[task]
    z, m, c = run.NEW["Pd"]
    parent, method = run.kl._inputs(z, m, c, ns, False)
    damped = replace(method, scf_damping=0.5, scf_damping_release_residual=1e-9)
    r = damped.solve(
        z,
        parent,
        jj_configs=[run.kl.JJConfig(parent, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    update = r.solver_diagnostics["undamped_orbital_update_norm"]
    print(ns, r.iterations, r.residual, update, flush=True)
    if (
        not r.converged
        or not 0 <= r.residual <= 1e-9
        or not 0 <= update <= 1e-8
        or r._bsp_data["ns"] != ns
        or r._bsp_data["ksp"] != 11
        or not 0 <= r.energy_components["max_same_kappa_overlap"] <= 1e-7
    ):
        raise ValueError("unresolved damped neutral state")
    return dict(
        spinor_sha256=run.breit.spinor_hash(r.orbitals_by_subshell()),
        residual=r.residual,
        update=update,
        iterations=r.iterations,
        energy_Ha=r.total_energy,
        eps_Ha=r.orbital_energies,
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        partial={str(l): run.kl.correlations(r, l) for l in limits},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["v160", "v200"])
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    before = sources()
    d = calculate(a.task)
    if sources() != before:
        raise ValueError("source drift")
    record = dict(
        name="Pd", inputs=run.NEW["Pd"], task=a.task, sources=before, result=d
    )
    (a.folder / f"Pd-{a.task}-damped.json").write_text(
        json.dumps(record, allow_nan=False) + "\n"
    )
