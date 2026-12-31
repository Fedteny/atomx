"""Physics gates for relativistic E1/M1 dipole matrices and chiroptical spectra.

Gates
-----
  C1  Hermiticity of Cartesian mu_xyz and m_xyz in jj-spinor basis.
  C2  Non-relativistic Lande g-factor sign and magnitude on H 1s1/2:
      <1s1/2, m=+1/2 | m_tilde_z | 1s1/2, m=+1/2> == -alpha/2 (to O(alpha^2)).
  C3  Free-ion limit: V_CF = 0 reproduces einstein_A_eL for 5d -> 4f and gives
      identically zero rotatory strength R == 0.
  C4  Centrosymmetric crystal field (O_h octahedron): R == 0 identically.
  C5  Chiral enantiomer mirror gate (R_i -> -R_i): energies, dipole strengths D,
      and radiative lifetimes are strictly invariant; every rotatory strength R,
      g_factor, and synthesized CPL spectrum strictly flips sign; |g| <= 2.
  C6  Length vs velocity gauge sign and consistency check on a local Coulomb
      hydrogenic transition (1s -> 2p).
"""

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import _m2_values, twoj
from atomx.constants import ALPHA
from atomx.methods.csf.crystal_field import (
    build_cf_operator,
    crystal_field_matrix,
    point_charge_bkq,
)
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.properties.transitions.angular import angular_eL
from atomx.properties.transitions.chiroptical import (
    compute_chiroptical_transitions,
    dipole_matrices_jj,
    radiative_lifetimes,
    synthesize_chiroptical_spectrum,
)
from atomx.properties.transitions.multipole import radial_eL
from atomx.properties.transitions.rates import einstein_A_eL


@pytest.fixture(scope="module")
def h_workspace():
    """Hydrogenic local-Coulomb Dirac workspace (pure -Z/r, occ=0.0)."""
    dhf = DFSolver(
        Z=1,
        subshells=[
            Subshell(n=1, kappa=-1, occupation=0.0),
            Subshell(n=2, kappa=1, occupation=0.0),
            Subshell(n=2, kappa=-2, occupation=0.0),
        ],
        ns=50,
        ks=9,
        starting_potential="coulomb",
    )
    res = dhf.solve()
    orbs = {k: (P, Q) for k, (P, Q, _) in res.orbitals_by_subshell().items()}
    return res, orbs, dhf.bsp_data


@pytest.fixture(scope="module")
def ce3_free_ion_workspace():
    """Ce3+ ([Xe] 4f^1 / 5d^1) Delta-SCF Dirac-Fock workspace."""
    core = [
        Subshell(n=1, kappa=-1, occupation=2.0),
        Subshell(n=2, kappa=-1, occupation=2.0),
        Subshell(n=2, kappa=1, occupation=2.0),
        Subshell(n=2, kappa=-2, occupation=4.0),
        Subshell(n=3, kappa=-1, occupation=2.0),
        Subshell(n=3, kappa=1, occupation=2.0),
        Subshell(n=3, kappa=-2, occupation=4.0),
        Subshell(n=3, kappa=2, occupation=4.0),
        Subshell(n=3, kappa=-3, occupation=6.0),
        Subshell(n=4, kappa=-1, occupation=2.0),
        Subshell(n=4, kappa=1, occupation=2.0),
        Subshell(n=4, kappa=-2, occupation=4.0),
        Subshell(n=4, kappa=2, occupation=4.0),
        Subshell(n=4, kappa=-3, occupation=6.0),
        Subshell(n=5, kappa=-1, occupation=2.0),
        Subshell(n=5, kappa=1, occupation=2.0),
        Subshell(n=5, kappa=-2, occupation=4.0),
    ]
    val_keys = [(4, 3), (4, -4), (5, 2), (5, -3)]
    val_orbs = {}
    val_energies = {}
    bsp = None
    res_ref = None
    for key in val_keys:
        dhf = DFSolver(
            Z=58,
            subshells=core + [Subshell(n=key[0], kappa=key[1], occupation=1.0)],
            ns=50,
            ks=9,
            starting_potential="tfda",
        )
        res = dhf.solve()
        orbs_all = {k: (P, Q) for k, (P, Q, _) in res.orbitals_by_subshell().items()}
        val_orbs[key] = orbs_all[key]
        val_energies[key] = float(res.total_energy)
        if bsp is None:
            bsp = dhf.bsp_data
            res_ref = res
    # Shift by common energy zero so diagonal is O(0.2 Ha) instead of -8860 Ha
    e0_ref = min(val_energies.values())
    val_energies = {k: e - e0_ref for k, e in val_energies.items()}
    spinors = [(n, k, m2) for (n, k) in val_keys for m2 in _m2_values(twoj(k))]
    return res_ref, val_orbs, val_energies, spinors, bsp


def test_c1_c2_hermiticity_and_lande_sign(h_workspace):
    """Cartesian mu_xyz, m_xyz are Hermitian and match H 1s1/2 Lande g=-2."""
    _, orbs, bsp = h_workspace
    spinors = [
        (n, k, m2)
        for (n, k) in [(1, -1), (2, 1), (2, -2)]
        for m2 in _m2_values(twoj(k))
    ]
    mu_xyz, m_xyz = dipole_matrices_jj(orbs, bsp, spinors)
    for axis in range(3):
        assert np.max(np.abs(mu_xyz[axis] - mu_xyz[axis].conj().T)) < 1e-14
        assert np.max(np.abs(m_xyz[axis] - m_xyz[axis].conj().T)) < 1e-14

    idx_up = spinors.index((1, -1, 1))
    idx_dn = spinors.index((1, -1, -1))
    # <1s1/2, +1/2 | m_tilde_z | 1s1/2, +1/2> = -alpha/2 * (1 + O(alpha^2))
    assert m_xyz[2, idx_up, idx_up].real == pytest.approx(-0.5 * ALPHA, rel=1e-4)
    assert m_xyz[2, idx_dn, idx_dn].real == pytest.approx(+0.5 * ALPHA, rel=1e-4)
    assert abs(m_xyz[2, idx_up, idx_up].imag) < 1e-15


def test_c3_free_ion_ce3_limit(ce3_free_ion_workspace):
    """Free-ion Ce3+ 5d -> 4f matches einstein_A_eL and has R == 0."""
    _, val_orbs, val_energies, spinors, bsp = ce3_free_ion_workspace
    mu_xyz, m_xyz = dipole_matrices_jj(val_orbs, bsp, spinors)
    E0 = np.array([val_energies[(n, k)] for (n, k, _) in spinors], dtype=float)
    C0 = np.eye(len(spinors), dtype=np.complex128)

    lines = compute_chiroptical_transitions(
        E0, C0, mu_xyz, m_xyz,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )
    assert len(lines) > 0
    # Zero rotatory strength in free ion
    assert max(abs(t.rotatory_strength) for t in lines) < 1e-15

    # Sum of Einstein A from one 5d3/2 sublevel to all 4f5/2 sublevels equals
    # einstein_A_eL(omega, S_E1, L=1, tj_i=3)
    idx_5d32 = spinors.index((5, 2, 1))
    A_sum = sum(t.einstein_A_s for t in lines
                if t.upper == idx_5d32 and spinors[t.lower][:2] == (4, 3))
    P4f, Q4f = val_orbs[(4, 3)]
    P5d, Q5d = val_orbs[(5, 2)]
    R_rad = radial_eL(P5d, Q5d, P4f, Q4f, bsp, L=1)
    S_e1 = (angular_eL(2, 3, 1) * R_rad) ** 2
    omega = val_energies[(5, 2)] - val_energies[(4, 3)]
    A_ref = einstein_A_eL(omega, S_e1, L=1, tj_i=twoj(2))
    assert A_sum == pytest.approx(A_ref, rel=1e-11)

    # Free-ion Ce3+ 2F5/2 - 2F7/2 splitting and 4f - 5d gap sanity bounds
    # (DF level without correlation: ~2000-2700 cm^-1 and ~35000-60000 cm^-1)
    from atomx.constants import HARTREE_CM1
    soc_4f = (val_energies[(4, -4)] - val_energies[(4, 3)]) * HARTREE_CM1
    gap_5d_4f = (val_energies[(5, 2)] - val_energies[(4, 3)]) * HARTREE_CM1
    assert 1800.0 < soc_4f < 2800.0
    assert 30000.0 < gap_5d_4f < 65000.0


def test_c4_centrosymmetric_zero_rotatory(ce3_free_ion_workspace):
    """Centrosymmetric O_h ligand shell gives identically zero R and g."""
    _, val_orbs, val_energies, spinors, bsp = ce3_free_ion_workspace
    R_lig = 5.0
    octa = [
        (-1.0, (R_lig, 0.0, 0.0)), (-1.0, (-R_lig, 0.0, 0.0)),
        (-1.0, (0.0, R_lig, 0.0)), (-1.0, (0.0, -R_lig, 0.0)),
        (-1.0, (0.0, 0.0, R_lig)), (-1.0, (0.0, 0.0, -R_lig)),
    ]
    bkq = point_charge_bkq(octa, (0.0, 0.0, 0.0), kmax=6,
                           r_inside=1.5, include_odd=True)
    cf = build_cf_operator(val_orbs, bsp, 58, 60, bkq, hermiticity="strict")
    H = np.diag([val_energies[(n, k)] for (n, k, _) in spinors]).astype(np.complex128)
    H += crystal_field_matrix(cf, spinors)
    evals, evecs = np.linalg.eigh(H)

    mu_xyz, m_xyz = dipole_matrices_jj(val_orbs, bsp, spinors)
    lines = compute_chiroptical_transitions(
        evals, evecs, mu_xyz, m_xyz,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )
    assert max(abs(t.rotatory_strength) for t in lines) < 1e-14


def test_c5_chiral_enantiomer_mirror_gate(ce3_free_ion_workspace):
    """Chiral Ce3+ complex vs mirror enantiomer: exact R/g sign flip, |g|<=2."""
    _, val_orbs, val_energies, spinors, bsp = ce3_free_ion_workspace
    # Low-symmetry chiral 7-coordinate shell (inspired by distorted O4N3 / Tp)
    chiral_r = [
        (-0.9, (4.3, 0.8, 1.4)),
        (-0.9, (-1.6, 4.1, 1.2)),
        (-0.9, (-2.3, -3.5, 1.7)),
        (-0.8, (1.2, -3.9, -1.9)),
        (-0.7, (3.2, -1.5, -2.8)),
        (-0.7, (-3.6, 1.1, -2.4)),
        (-0.6, (0.5, 1.8, -4.4)),
    ]
    chiral_s = [(q, (-x, -y, -z)) for q, (x, y, z) in chiral_r]
    mu_xyz, m_xyz = dipole_matrices_jj(val_orbs, bsp, spinors)

    def solve_enantiomer(ligands):
        bkq = point_charge_bkq(ligands, (0.0, 0.0, 0.0), kmax=6,
                               r_inside=1.5, include_odd=True)
        cf = build_cf_operator(val_orbs, bsp, 58, 60, bkq, hermiticity="strict")
        H = np.diag(
            [val_energies[(n, k)] for (n, k, _) in spinors]
        ).astype(np.complex128)
        H += crystal_field_matrix(cf, spinors)
        evals, evecs = np.linalg.eigh(H)
        # Note: Kramers doublets are degenerate in zero B-field; sum R and D
        # over degenerate manifolds or evaluate synthesized spectra directly.
        lines = compute_chiroptical_transitions(
            evals, evecs, mu_xyz, m_xyz,
            lower_indices=range(14),
            upper_indices=range(14, 24),
        )
        taus = radiative_lifetimes(lines, upper_indices=range(14, 24))
        grid = np.linspace(150.0, 500.0, 701)
        em = synthesize_chiroptical_spectrum(
            lines, evals, grid, mode="emission", temperature_K=298.15, fwhm_nm=15.0
        )
        ab = synthesize_chiroptical_spectrum(
            lines, evals, grid, mode="absorption", temperature_K=298.15, fwhm_nm=15.0
        )
        return evals, lines, taus, em, ab

    Er, lines_r, taus_r, em_r, ab_r = solve_enantiomer(chiral_r)
    Es, lines_s, taus_s, em_s, ab_s = solve_enantiomer(chiral_s)

    # Energies and radiative lifetimes strictly invariant under inversion
    assert np.allclose(Er, Es, atol=1e-12)
    for u in range(14, 24):
        assert taus_r[u] == pytest.approx(taus_s[u], rel=1e-10)
        assert 1e-10 < taus_r[u] < 1e-5  # physical ns-scale Ce3+ 5d->4f lifetime

    # Bounded dissymmetry factor |g| <= 2 on every line and grid point
    for tr in lines_r:
        assert abs(tr.g_factor) <= 2.0 + 1e-12
    assert np.max(np.abs(em_r["g_spectrum"])) <= 2.0 + 1e-12

    # Nontrivial chiroptical signal and exact mirror sign flip on both PL/CPL & Abs/CD
    assert np.max(np.abs(em_r["differential"])) > 0.0
    assert np.max(np.abs(ab_r["differential"])) > 0.0
    assert np.allclose(em_r["intensity"], em_s["intensity"], rtol=1e-10, atol=1e-15)
    assert np.allclose(em_r["differential"], -em_s["differential"], rtol=1e-10, atol=1e-15)
    assert np.allclose(em_r["g_spectrum"], -em_s["g_spectrum"], rtol=1e-10, atol=1e-12)
    assert np.allclose(ab_r["intensity"], ab_s["intensity"], rtol=1e-10, atol=1e-15)
    assert np.allclose(ab_r["differential"], -ab_s["differential"], rtol=1e-10, atol=1e-15)


def test_c6_velocity_gauge_sign_and_validation(h_workspace):
    """Velocity gauge matches length gauge sign and validates required inputs."""
    res, orbs, bsp = h_workspace
    spinors = [(1, -1, 1), (2, -2, 1)]
    with pytest.raises(ValueError, match="orbital_energies"):
        dipole_matrices_jj(orbs, bsp, spinors, gauge="velocity")

    oe = {
        (1, -1): float(res.orbital_energies["1s1/2"]),
        (2, -2): float(res.orbital_energies["2p3/2"]),
    }
    mu_len, _ = dipole_matrices_jj(orbs, bsp, spinors, gauge="length")
    mu_vel, _ = dipole_matrices_jj(
        orbs, bsp, spinors, gauge="velocity", orbital_energies=oe
    )
    # Same sign on the 1s -> 2p3/2 z-component
    v_len = mu_len[2, 0, 1].real
    v_vel = mu_vel[2, 0, 1].real
    assert v_len != 0.0
    assert np.sign(v_len) == np.sign(v_vel)
    # Both agree to <5e-5 on the pure-Coulomb local Dirac Hamiltonian
    assert abs(v_vel - v_len) / abs(v_len) < 5e-5
