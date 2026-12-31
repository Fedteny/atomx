"""Relaxed s vacancies and their neutral-field self energies, without line references."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from atomx.config.jj_coupling import JJConfig
from atomx.methods import compact_poles as cp
from atomx.radial_state import native_radial_state
from docs.nist_next import run
from docs.nist_response import km
from docs.nist_spin import breit
from docs.non_xas import xes

S = {"L1": "2s1/2", "M1": "3s1/2"}
HERE = Path(__file__).resolve().parent


def sources():
    return km.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [Path(__file__).resolve(), Path(cp.__file__).resolve()]
    }


def solve(name, task):
    z, mass, config = run.NEW[name]
    ns, limits = run.TASKS[task]
    parent, method = run.kl._inputs(z, mass, config, ns, not limits)
    if limits and name == "Pd":
        method = replace(method, scf_damping=0.5, scf_damping_release_residual=1e-9)

    def state(target):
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
        row = dict(
            occupation={s.label: s.occupation for s in target},
            nucleus=diag["_nuclear_profile"],
            iterations=r.iterations,
            residual=r.residual,
            update=diag["undamped_orbital_update_norm"],
            max_same_kappa_overlap=r.energy_components["max_same_kappa_overlap"],
            spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        )
        if (
            not r.converged
            or not 0 <= row["residual"] <= 1e-9
            or not 0 <= row["update"] <= 1e-8
            or not 0 <= row["max_same_kappa_overlap"] <= 1e-7
            or any(
                r._bsp_data[k] != v for k, v in (("ns", ns), ("ksp", 11), ("ksq", 11))
            )
            or row["nucleus"]["requested_mass_number"] != mass
            or row["nucleus"]["model"] != "fermi"
            or row["occupation"] != {s.label: s.occupation for s in r.subshells}
        ):
            raise ArithmeticError(f"{name} {task} unresolved stationary state {row}")
        return r, row

    if limits:
        r, row = state(parent)
        row["partial"] = {}
        for l in limits:
            poles, counts, gram = cp.removal_poles(r, S.values(), lmax=l)
            row["partial"][str(l)] = dict(
                terms_Ha={h: asdict(poles[label]) for h, label in S.items()},
                counts={str(k): v for k, v in counts.items()},
                gram=gram,
            )
        return row

    out = {}
    for h, label in S.items():
        r, d = state(
            [
                replace(s, occupation=s.occupation - int(label == s.label))
                for s in parent
            ]
        )
        app = r.correction_application
        b = r.energy_components["E_Breit"]
        diag = r.solver_diagnostics
        if (
            sum(d["occupation"].values()) != z - 1
            or diag["_core_hole_rotation_mode"] != "local_stationary_v1"
            or diag["_breit_provenance"]["mode"] != "dbsr_hf"
            or app.skipped
            or app.stage != "post_scf"
            or not abs(app.base_energy + b - r.total_energy) < 1e-9
        ):
            raise ArithmeticError("changed s vacancy or correction model")
        native = native_radial_state(r)
        occ = list(native.occupied)
        ws = native.correction_workspace()
        se = km.get_backend("shabaev").compute(occ, ws, z)
        vp = km.compute_vp_energy(occ, ws, z)
        wk = km.compute_wk_vp_energy(occ, ws, z, method="fmn")
        if (
            set(se.per_orbital) != d["occupation"].keys()
            or {k: n for _, _, n, _, k in occ} != d["occupation"]
            or not 0 < wk < -vp
            or not np.isfinite(se.E_SE)
        ):
            raise ArithmeticError("incomplete self-energy")
        # 'K' only selects (2J, parity)=(1,+1) in csf_for. It also
        # requires an exact match to the requested 2s or 3s occupation.
        op = breit.operators(r, "K", mass * breit.U_ME)
        if d["spinor_sha256"] != op["spinor_sha256"]:
            raise ValueError("changed spinors")
        d.update(
            terms_Ha=dict(DF=app.base_energy, Breit=b, VP=vp),
            shabaev_Ha=se.E_SE,
            wk_Ha=wk,
            **op,
        )
        out[h] = d
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=run.NEW)
    p.add_argument("task", choices=run.TASKS)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    before = sources()
    data = dict(
        name=a.name,
        task=a.task,
        inputs=run.NEW[a.name],
        sources=before,
        result=solve(a.name, a.task),
    )
    if before != sources():
        raise RuntimeError("source drift")
    (a.folder / f"{a.name}-{a.task}.json").write_text(
        json.dumps(data, allow_nan=False) + "\n"
    )
