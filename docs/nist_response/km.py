"""Extra emission channels on the fixed nist_next Hamiltonian, no experimental inputs."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from atomx.config.jj_coupling import JJConfig
from atomx.corrections.qed import compute_vp_energy, compute_wk_vp_energy
from atomx.corrections.qedmod import get_backend
from atomx.methods.hole_self_energy import removal_poles
from atomx.radial_state import native_radial_state
from docs.nist_next import restart, run
from docs.nist_spin import breit
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
M = {"M2": "3p1/2", "M3": "3p3/2"}


def sources():
    return restart.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [
            Path(__file__).resolve(),
            Path(removal_poles.__code__.co_filename).resolve(),
        ]
    }


def calculate(name, task):
    z, m, c = run.NEW[name]
    ns, limits = run.TASKS[task]
    parent, method = run.kl._inputs(z, m, c, ns, not limits)
    if limits and name == "Pd":
        method = replace(method, scf_damping=0.5, scf_damping_release_residual=1e-9)

    def solve(target):
        r = method.solve(
            z,
            target,
            jj_configs=[JJConfig(target, 1.0)],
            ns=ns,
            use_physics_grid=False,
            r_max=75.0,
            tol=1e-9,
            orbital_tolerance=1e-8,
            max_iter=160,
        )
        diag = r.solver_diagnostics
        upd = diag["undamped_orbital_update_norm"]
        ec = r.energy_components
        occ = {s.label: s.occupation for s in target}
        if (
            not r.converged
            or not 0 <= r.residual <= 1e-9
            or not 0 <= upd <= 1e-8
            or not 0 <= ec["max_same_kappa_overlap"] <= 1e-7
            or r._bsp_data["ns"] != ns
            or r._bsp_data["ksp"] != 11
            or {s.label: s.occupation for s in r.subshells} != occ
            or diag["_nuclear_profile"]["requested_mass_number"] != m
        ):
            raise ArithmeticError(f"nonstationary {r.residual=} {upd=}")
        return r, dict(
            occupation=occ,
            nucleus=diag["_nuclear_profile"],
            iterations=r.iterations,
            residual=r.residual,
            update=upd,
            max_same_kappa_overlap=ec["max_same_kappa_overlap"],
            spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        )

    if limits:
        r, d = solve(parent)
        partial = d["partial"] = {}
        for l in limits:
            poles, counts, gram = removal_poles(
                r, M.values(), lmax=l, ceiling=np.finfo(float).max
            )
            partial[str(l)] = dict(
                terms_Ha={h: asdict(poles[label]) for h, label in M.items()},
                counts={str(k): v for k, v in counts.items()},
                gram=gram,
            )
        return d

    out = {}
    for h, label in M.items():
        target = [
            replace(s, occupation=s.occupation - int(s.label == label)) for s in parent
        ]
        r, d = solve(target)
        app = r.correction_application
        ec = r.energy_components
        diag = r.solver_diagnostics
        if (
            sum(d["occupation"].values()) != z - 1
            or diag["_core_hole_rotation_mode"] != "local_stationary_v1"
            or app.skipped
            or app.stage != "post_scf"
            or diag["_breit_provenance"]["mode"] != "dbsr_hf"
            or not abs(app.base_energy + ec["E_Breit"] - r.total_energy) < 1e-9
        ):
            raise ValueError("invalid singly ionized state")
        native = native_radial_state(r)
        occupied = list(native.occupied)
        ws = native.correction_workspace()
        vp = compute_vp_energy(occupied, ws, z)
        se = get_backend("shabaev").compute(occupied, ws, z)
        wk = compute_wk_vp_energy(occupied, ws, z, method="fmn")
        if (
            set(se.per_orbital) != d["occupation"].keys()
            or {key: n for _, _, n, _, key in occupied} != d["occupation"]
            or not 0 < wk < -vp
        ):
            raise ValueError("inconsistent corrections")
        d.update(
            terms_Ha=dict(DF=app.base_energy, Breit=ec["E_Breit"], VP=vp),
            shabaev_Ha=se.E_SE,
            wk_Ha=wk,
        )
        # The selector fixes only (2J, parity). csf_for additionally matches
        # every occupation against this 3p vacancy, not a 2p vacancy.
        angular = breit.operators(r, "L" + h[1], m * breit.U_ME)
        if d["spinor_sha256"] != angular["spinor_sha256"]:
            raise ValueError("changed spinors")
        d.update(angular)
        out[h] = d
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=run.NEW)
    ap.add_argument("task", choices=run.TASKS)
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    before = sources()
    row = calculate(a.name, a.task)
    if sources() != before:
        raise ValueError("source changed")
    data = dict(
        name=a.name, inputs=run.NEW[a.name], task=a.task, result=row, sources=before
    )
    (a.folder / f"{a.name}-{a.task}.json").write_text(
        json.dumps(data, allow_nan=False) + "\n"
    )
