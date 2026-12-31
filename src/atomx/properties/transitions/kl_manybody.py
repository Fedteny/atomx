"""Research Kα energies of isolated closed-shell s,p,d parents through Ba.

One-vacancy terms use relaxed Dirac–Coulomb spinors. Retardation and recoil
use the same orbitals. The neutral Coulomb correction has its own basis,
with the second-order spherical response removed. No experimental inputs,
width fitting, intensities, material screening or magnetic correlation.
"""

from dataclasses import asdict, replace

import numpy as np

from atomx.config.jj_coupling import JJConfig
from atomx.corrections.qed import compute_vp_energy, compute_wk_vp_energy
from atomx.corrections.qedmod import get_backend
from atomx.methods import hole_self_energy
from atomx.properties.transitions import k_emission as ke
from atomx.radial_state import native_radial_state

LABELS = {"K": "1s1/2", "L2": "2p1/2", "L3": "2p3/2"}


def _inputs(z, mass, config, ns, corrected):
    if (
        type(z) is not int
        or z not in (10, 12, 18, 20, 30, 36, 38, 46, 48, 54, 56)
        or type(mass) is not int
        or mass < z
        or type(ns) is not int
        or ns < 120
    ):
        raise ValueError("unsupported closed shell, mass or basis size")
    shells = ke._parent(z, config)
    if any(s.l > 2 or s.n > 6 for s in shells):
        raise ValueError("only occupied s,p,d shells up to n=6 supported")
    method = ke.DiracFock(
        nuclear=ke.NuclearModel.FERMI,
        nuclear_mass_number=mass,
        basis_order=11,
        breit=corrected,
        qed=False,
        exchange_contraction="orbital",
    )
    return shells, method


def vacancy(z, mass, config, hole, ns=120):
    """Solve one relaxed vacancy and evaluate the Shabaev operator directly.

    Return the native solution and ledger for independent angular contractions.
    The ledger still needs finite-frequency exchange and recoil before use.
    """
    if hole not in LABELS:
        raise ValueError("invalid vacancy")
    shells, method = _inputs(z, mass, config, ns, True)
    target = [
        replace(s, occupation=s.occupation - int(s.label == LABELS[hole]))
        for s in shells
    ]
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
    app = r.correction_application
    ec = r.energy_components
    expected = {s.label: s.occupation for s in target}
    if (
        not r.converged
        or not 0 <= r.residual <= 1e-9
        or not 0 <= diag["undamped_orbital_update_norm"] <= 1e-8
        or not 0 <= ec["max_same_kappa_overlap"] <= 1e-7
        or {s.label: s.occupation for s in r.subshells} != expected
        or sum(expected.values()) != z - 1
        or r._bsp_data["ns"] != ns
        or r._bsp_data["ksp"] != 11
        or diag["_core_hole_rotation_mode"] != "local_stationary_v1"
        or diag["_nuclear_profile"]["model"] != "fermi"
        or app.skipped
        or app.stage != "post_scf"
        or diag["_breit_provenance"]["mode"] != "dbsr_hf"
        or not abs(app.base_energy + ec["E_Breit"] - r.total_energy) < 1e-9
    ):
        raise ArithmeticError(
            f"Z={z} {hole} ns={ns}: invalid vacancy, residual={r.residual}, update={diag['undamped_orbital_update_norm']}"
        )
    d = dict(
        occupation=expected,
        nucleus=diag["_nuclear_profile"],
        iterations=r.iterations,
        residual=r.residual,
        update=diag["undamped_orbital_update_norm"],
        max_same_kappa_overlap=ec["max_same_kappa_overlap"],
    )
    native = native_radial_state(r)
    occupied = list(native.occupied)
    ws = native.correction_workspace()
    if (
        native.equation != "dirac"
        or native.representation != "bspline"
        or {label: n for _, _, n, k, label in occupied} != d["occupation"]
        or d["nucleus"]["requested_mass_number"] != mass
    ):
        raise ValueError("vacancy provenance mismatch")
    vp = compute_vp_energy(occupied, ws, z)
    d["terms_Ha"] = dict(DF=app.base_energy, Breit=ec["E_Breit"], VP=vp)
    se = get_backend("shabaev").compute(occupied, ws, z)
    wk = compute_wk_vp_energy(occupied, ws, z, method="fmn")
    if (
        not 0 < wk < -vp
        or not np.isfinite(se.E_SE)
        or set(se.per_orbital) != set(d["occupation"])
    ):
        raise ValueError("invalid radiative expectation")
    d.update(shabaev_Ha=se.E_SE, wk_Ha=wk)
    return r, d


def neutral(z, mass, config, ns=200):
    """Neutral V^N field for differential correlation."""
    shells, method = _inputs(z, mass, config, ns, False)
    r = method.solve(
        z,
        shells,
        jj_configs=[JJConfig(shells, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    if (
        not r.converged
        or r._bsp_data["ns"] != ns
        or r._bsp_data["ksp"] != 11
        or not r.residual <= 1e-9
        or not r.solver_diagnostics["undamped_orbital_update_norm"] <= 1e-8
    ):
        raise ArithmeticError(f"Z={z} neutral ns={ns} unresolved DF {r.residual}")
    return r


def correlations(result, lmax=11):
    """Project out all occupied spinors, without an energy ceiling."""
    poles, counts, gram = hole_self_energy.removal_poles(
        result, LABELS.values(), lmax=lmax, ceiling=np.finfo(float).max
    )
    return dict(
        gram=gram,
        counts={str(k): n for k, n in counts.items()},
        terms_Ha={k: asdict(poles[label]) for k, label in LABELS.items()},
    )
