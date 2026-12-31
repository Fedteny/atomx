"""Radiative controls for separately relaxed K and L vacancies.

Finite-nucleus Welton screening (Nguyen et al., Radiat. Phys. Chem. 204,
110644, Eq. 11, option 5). The hydrogenic SE table is left untouched.
This is a diagonal one-electron model on the specified DF orbitals.
"""

import numpy as np
from scipy.special import expit

from atomx.corrections.qed import compute_wk_vp_energy
from atomx.corrections.qedmod import get_backend
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices, solve_dirac
from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays
from atomx.physics.dirac import hydrogenic_dirac_energy
from atomx.potentials.nuclear import make_nuclear_potential, nuclear_profile


def _fermi_overlap(p, q, ws, weights):
    """Integral with the common factor 4πρ₀ removed from ∇²V_nuc."""
    large, small = eval_orbital_pair(p, q, ws)
    rho = large**2 + small**2
    if not abs(np.sum(ws["grw"] * rho) - 1) < 1e-7:
        raise ValueError("unnormalized Dirac spinor")
    contact = float(np.sum(weights * rho))
    if not 0 < contact < np.inf:
        raise ArithmeticError("unresolved nuclear overlap")
    return contact


def _references(z, mass_number, shells, ws):
    """Group roots by κ and assemble the unscreened field once per channel."""
    ns = ws["ns"]
    if ws["ksp"] != ws["ksq"] or ns != ws["nsp"] or ns != ws["nsq"]:
        raise ValueError("expected the same-order KL B-spline basis")
    potential = make_nuclear_potential(z, "fermi", mass_number)
    for kappa in sorted({s.kappa for s in shells}):
        h, metric = build_dirac_matrices(ns, kappa, z, ws, potential)
        roots = solve_dirac(h, metric, ns, kappa)
        for shell in shells:
            if shell.kappa != kappa:
                continue
            # Same-order bases have one spurious root for positive κ.
            idx = shell.n - shell.l - 1 + int(kappa > 0)
            p, q, energy = roots.get_orbital(idx, tolerance=1e-9)
            point = hydrogenic_dirac_energy(shell.n, kappa, z)
            if not abs(energy / point - 1.0) < 1e-3:
                raise ArithmeticError(f"unexpected one-electron root {shell.label}")
            yield shell, p, q, float(energy)


def radiative_terms(result):
    """Return per-electron shifts (Ha) and state sums on a KL DF solution.

    One-electron self-energies are alternatives. WK is additive to Uehling.
    No energy is modified in place. Reference spinors use the vacancy's
    nuclear model and basis, including the same outer boundary.
    """
    from atomx.radial_state import native_radial_state

    z = result.Z
    profile = result.solver_diagnostics["_nuclear_profile"]
    mass = profile["requested_mass_number"]
    if (
        not result.converged
        or not 10 <= z <= 36
        or mass is None
        or profile != nuclear_profile(z, "fermi", mass)
    ):
        raise ValueError("require converged finite-nucleus KL solution, 10 <= Z <= 36")
    shells = result.subshells
    holes = [
        (s.n, s.kappa, s.j2 + 1 - s.occupation)
        for s in shells
        if s.occupation != s.j2 + 1
    ]
    if (
        sum(s.occupation for s in shells) != z - 1
        or holes not in ([(1, -1, 1)], [(2, 1, 1)], [(2, -2, 1)])
        or any(s.n > 4 or s.l > 2 for s in shells)
    ):
        raise ValueError(
            "expected a single K, L2 or L3 vacancy in a closed s,p,d parent through n=4"
        )
    native = native_radial_state(result)
    if native.equation != "dirac" or native.representation != "bspline":
        raise ValueError("KL screening requires Dirac B-splines")
    return _terms(
        z,
        profile,
        result.subshells,
        list(native.occupied),
        native.correction_workspace(),
    )


def _terms(z, profile, shells, occupied, ws):
    identities = {(s.label, s.kappa, s.occupation) for s in shells}
    if len(identities) != len(occupied) or identities != {
        (label, k, occ) for p, q, occ, k, label in occupied
    }:
        raise ValueError("inconsistent state orbitals")
    r, w = workspace_arrays(ws)
    weights = w * expit(
        (profile["half_density_radius_bohr"] - r) / profile["diffuseness_bohr"]
    )
    mass = profile["requested_mass_number"]
    hydrogen = {}
    for s, p, q, energy in _references(z, mass, shells, ws):
        hydrogen[s.label] = dict(
            energy_Ha=energy, overlap=_fermi_overlap(p, q, ws, weights)
        )
    mohr = get_backend("mohr")
    bare = mohr.compute(occupied, None, z).per_orbital
    screened = mohr.compute(occupied, ws, z)
    nonlocal_se = get_backend("shabaev").compute(occupied, ws, z)
    orbitals = {}
    welton = 0.0
    for p, q, occ, _k, label in occupied:
        contact = _fermi_overlap(p, q, ws, weights)
        se = bare[label] * contact / hydrogen[label]["overlap"]
        orbitals[label] = dict(
            reference=hydrogen[label],
            overlap=contact,
            bare_Ha=bare[label],
            mohr_Ha=screened.per_orbital[label],
            shabaev_Ha=nonlocal_se.per_orbital[label],
            welton_Ha=se,
        )
        welton += occ * se
    return dict(
        orbitals=orbitals,
        se_Ha=dict(mohr=screened.E_SE, shabaev=nonlocal_se.E_SE, welton=welton),
        wk_Ha=compute_wk_vp_energy(occupied, ws, z, method="fmn"),
    )
