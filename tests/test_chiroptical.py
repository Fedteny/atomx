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
      and partial radiative lifetimes are invariant. Summed R over each pair
      of Kramers doublets and synthesized CD/CPL flip sign, |g| <= 2.
  C6  Length vs velocity gauge sign and consistency check on a local Coulomb
      hydrogenic transition (1s -> 2p).
  C7  Phase-invariant product of the two E1 and off-diagonal M1 elements.
  C8  Signed, shared finite frequency on deliberately mixed nonlocal-model lines.
  C9  Absolute areas, fixed population under line selection and partial lifetimes.
  C10 Invariance to degenerate rotations including a dark combination.
  C11 Oblique exterior charge versus Cartesian E1 and M1 spin-flip phase.
  C12 Signed gauge agreement for a parity mixture in a local Coulomb potential.
"""

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import _m2_values, twoj
from atomx.constants import ALPHA, AU_RATE_PER_S
from atomx.methods.csf.crystal_field import point_charge_matrix
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.properties.transitions.angular import angular_eL
from atomx.properties.transitions.chiroptical import (
    compute_chiroptical_transitions,
    dipole_matrices_jj,
    radiative_lifetimes,
    radiative_transitions_jj,
    synthesize_chiroptical_spectrum,
)
from atomx.properties.transitions.multipole import (
    radial_eL,
    radial_eL_velocity,
    radial_mL,
)
from atomx.properties.transitions.rates import einstein_A_eL


@pytest.fixture(scope="module")
def h_workspace():
    """Hydrogenic local-Coulomb Dirac workspace (pure -Z/r, occ=0.0)."""
    dhf = DFSolver(
        Z=1,
        subshells=[
            Subshell(n=1, kappa=-1, occupation=0.0),
            Subshell(n=2, kappa=-1, occupation=0.0),
            Subshell(n=2, kappa=1, occupation=0.0),
            Subshell(n=2, kappa=-2, occupation=0.0),
        ],
        ns=50,
        ks=9,
        starting_potential="coulomb",
    )
    res = dhf.solve()
    assert res.converged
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
        assert res.converged
        if bsp is not None:
            for name in ("t", "tp", "gr", "grw"):
                np.testing.assert_array_equal(bsp.get(name), dhf.bsp_data.get(name))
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
        E0,
        C0,
        mu_xyz,
        m_xyz,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )
    assert len(lines) > 0
    # Zero rotatory strength in free ion
    assert max(abs(t.rotatory_strength) for t in lines) < 1e-15

    # Sum of Einstein A from one 5d3/2 sublevel to all 4f5/2 sublevels equals
    # einstein_A_eL(omega, S_E1, L=1, tj_i=3)
    idx_5d32 = spinors.index((5, 2, 1))
    A_sum = sum(
        t.einstein_A_s
        for t in lines
        if t.upper == idx_5d32 and spinors[t.lower][:2] == (4, 3)
    )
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
        (-1.0, (R_lig, 0.0, 0.0)),
        (-1.0, (-R_lig, 0.0, 0.0)),
        (-1.0, (0.0, R_lig, 0.0)),
        (-1.0, (0.0, -R_lig, 0.0)),
        (-1.0, (0.0, 0.0, R_lig)),
        (-1.0, (0.0, 0.0, -R_lig)),
    ]
    H = np.diag([val_energies[(n, k)] for (n, k, _) in spinors]).astype(np.complex128)
    H += point_charge_matrix(
        val_orbs, bsp, spinors, octa, (0.0, 0.0, 0.0), include_odd=True
    )
    evals, evecs = np.linalg.eigh(H)

    mu_xyz, m_xyz = dipole_matrices_jj(val_orbs, bsp, spinors)
    lines = compute_chiroptical_transitions(
        evals,
        evecs,
        mu_xyz,
        m_xyz,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )
    assert max(abs(t.rotatory_strength) for t in lines) < 1e-14


@pytest.mark.parametrize("gauge", [None, "length", "velocity"])
def test_c5_chiral_enantiomer_mirror_gate(ce3_free_ion_workspace, gauge):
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
        H = np.diag([val_energies[(n, k)] for (n, k, _) in spinors]).astype(
            np.complex128
        )
        H += point_charge_matrix(
            val_orbs, bsp, spinors, ligands, (0.0, 0.0, 0.0), include_odd=True
        )
        evals, evecs = np.linalg.eigh(H)
        d_weight = np.sum(abs(evecs[14:]) ** 2, axis=0)
        assert d_weight[:14].max() < 0.5 < d_weight[14:].min()
        # Note: Kramers doublets are degenerate in zero B-field; sum R and D
        # over degenerate manifolds or evaluate synthesized spectra directly.
        bounds = dict(lower_indices=range(14), upper_indices=range(14, 24))
        if gauge is None:
            lines = compute_chiroptical_transitions(
                evals, evecs, mu_xyz, m_xyz, **bounds
            )
        else:
            lines = radiative_transitions_jj(
                evals, evecs, val_orbs, bsp, spinors, gauge=gauge, **bounds
            )
        assert len(lines) == 140
        # Only branches to the low manifold enter these partial lifetimes.
        taus = radiative_lifetimes(lines, upper_indices=range(14, 24))
        grid = np.linspace(150.0, 500.0, 701)
        em = synthesize_chiroptical_spectrum(
            lines,
            evals,
            grid,
            mode="emission",
            initial_indices=range(14, 24),
            temperature_K=298.15,
            fwhm_nm=15.0,
        )
        ab = synthesize_chiroptical_spectrum(
            lines,
            evals,
            grid,
            mode="absorption",
            initial_indices=range(14),
            temperature_K=298.15,
            fwhm_nm=15.0,
        )
        return evals, lines, taus, em, ab

    Er, lines_r, taus_r, em_r, ab_r = solve_enantiomer(chiral_r)
    Es, lines_s, taus_s, em_s, ab_s = solve_enantiomer(chiral_s)

    # Compare invariant doublet sums. LAPACK can rotate Kramers pairs independently.
    np.testing.assert_allclose(Er, Es, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Er[::2], Er[1::2], rtol=0, atol=1e-12)

    def strengths(lines):
        blocks = np.zeros((2, 7, 5))
        for line in lines:
            blocks[:, line.lower // 2, (line.upper - 14) // 2] += [
                line.dipole_strength,
                line.rotatory_strength,
            ]
        return blocks

    D_r, R_r = strengths(lines_r)
    D_s, R_s = strengths(lines_s)
    np.testing.assert_allclose(D_r, D_s, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(R_r, -R_s, rtol=1e-10, atol=1e-15)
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
    assert np.allclose(
        em_r["differential"], -em_s["differential"], rtol=1e-10, atol=1e-15
    )
    assert np.allclose(em_r["g_spectrum"], -em_s["g_spectrum"], rtol=1e-10, atol=1e-12)
    assert np.allclose(ab_r["intensity"], ab_s["intensity"], rtol=1e-10, atol=1e-15)
    assert np.allclose(
        ab_r["differential"], -ab_s["differential"], rtol=1e-10, atol=1e-15
    )


def test_c6_velocity_gauge_sign_and_validation(h_workspace):
    """Velocity gauge matches length gauge sign and validates required inputs."""
    res, orbs, bsp = h_workspace
    spinors = [(1, -1, 1), (2, -2, 1)]
    with pytest.raises(ValueError, match="omega_ha"):
        dipole_matrices_jj(orbs, bsp, spinors, gauge="velocity")
    for bad in [0, np.nan, np.inf, True, "1"]:
        with pytest.raises(ValueError, match="omega_ha"):
            dipole_matrices_jj(orbs, bsp, spinors, gauge="velocity", omega_ha=bad)

    omega = float(res.orbital_energies["1s1/2"] - res.orbital_energies["2p3/2"])
    mu_len, _ = dipole_matrices_jj(orbs, bsp, spinors, gauge="length", omega_ha=omega)
    mu_vel, _ = dipole_matrices_jj(orbs, bsp, spinors, gauge="velocity", omega_ha=omega)
    # Same sign on the 1s -> 2p3/2 z-component
    v_len = mu_len[2, 0, 1].real
    v_vel = mu_vel[2, 0, 1].real
    assert v_len != 0.0
    assert np.sign(v_len) == np.sign(v_vel)
    # Both agree to <5e-5 on the pure-Coulomb local Dirac Hamiltonian
    assert abs(v_vel - v_len) / abs(v_len) < 5e-5


def test_c7_off_diagonal_m1_sign_from_hydrogen_ls_limit(h_workspace):
    """A closed product kills arbitrary radial signs but retains the M1 phase."""
    _, orbs, bsp = h_workspace
    spinors = [(1, -1, 1), (2, 1, 1), (2, -2, 1)]
    mu, m = dipole_matrices_jj(orbs, bsp, spinors)
    # In the (m_l=0,up),(m_l=1,down) basis p_1/2 and p_3/2 have
    # coefficients (-1,sqrt(2))/sqrt(3), (sqrt(2),1)/sqrt(3).
    # Thus -alpha/2 (L_z + 2 S_z) has off-diagonal +alpha*sqrt(2)/6.
    # The analytic 1s-2p radial integral is 256/(81*sqrt(6)) bohr.
    radial = 256 / (81 * np.sqrt(6))
    loop = mu[2, 0, 1] * m[2, 1, 2] * mu[2, 2, 0]
    assert loop == pytest.approx(-ALPHA * radial**2 / 27, rel=2e-4)
    assert abs(m[2, 1, 2]) == pytest.approx(ALPHA * np.sqrt(2) / 6, rel=2e-4)


@pytest.mark.parametrize(
    "gauge,radial", [("length", radial_eL), ("velocity", radial_eL_velocity)]
)
def test_c8_mixed_signed_frequency_and_reversal(h_workspace, gauge, radial):
    _, orbs, bsp = h_workspace
    spinors = [(1, -1, 1), (2, 1, 1), (2, -2, 1)]
    # Two mixed states at deliberately different energies from the
    # Coulomb orbital gaps isolate the state-frequency contraction.
    E = [0, 0.231, 0.271]
    C = np.eye(3, dtype=complex)
    C[1:, 1:] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    lines = radiative_transitions_jj(E, C, orbs, bsp, spinors, gauge=gauge)
    assert len(lines) == 3
    for tr in lines:
        w = tr.omega_ha
        forward = dipole_matrices_jj(orbs, bsp, spinors, gauge=gauge, omega_ha=w)
        reverse = dipole_matrices_jj(orbs, bsp, spinors, gauge=gauge, omega_ha=-w)
        for pos, neg in zip(forward, reverse, strict=True):
            np.testing.assert_allclose(
                pos, neg.conj().swapaxes(1, 2), atol=1e-15, rtol=1e-14
            )
        if tr.lower == 0:
            expected = sum(
                coeff
                * C[j, tr.upper]
                * radial(
                    *orbs[2, k], *orbs[1, -1], bsp, kappa_i=k, kappa_f=-1, omega=-w
                )
                for j, k, coeff in [(1, 1, 1 / 3), (2, -2, -np.sqrt(2) / 3)]
            )
            assert tr.mu_vec[2] == pytest.approx(expected, rel=1e-13)
        else:
            assert tr.md_strength > 0
        # M1 must carry the same photon magnitude, also on diagonal pairs.
        # The angular coefficient is 1/3. The radial kernel already sums PQ and QP.
        m11 = (1 / 3) * radial_mL(*orbs[1, -1], *orbs[1, -1], bsp, omega=w)
        assert reverse[1][2, 0, 0] == pytest.approx(m11, rel=1e-13)
    with pytest.raises(ValueError, match="Hermitian"):
        compute_chiroptical_transitions(E, C, *forward)


def _toy_lines(C, **kwargs):
    # Saturate the |g|<=2 bound with imaginary, Hermitian M1.
    mu = np.zeros((3, 3, 3), complex)
    m = np.zeros_like(mu)
    mu[0, :2, 2] = mu[0, 2, :2] = 1
    m[0, :2, 2], m[0, 2, :2] = -1j, 1j
    return compute_chiroptical_transitions([0, 0, 0.1], C, mu, m, **kwargs)


def test_c9_absolute_areas_fixed_population_and_partial_lifetime():
    E = [0, 0, 0.1]
    grid = np.linspace(350, 550, 2001)
    lines = _toy_lines(np.eye(3))
    assert len(lines) == 2
    first = lines[:1]
    assert first[0].rotatory_strength == 1
    assert first[0].g_factor == 2
    f = 2 * 0.1 * 2 / 3
    A = (4 / 3) * ALPHA**3 * 0.1**3 * 2 * AU_RATE_PER_S
    for restricted, expected in [(lines, f), (first, f / 2), ([], 0)]:
        ab = synthesize_chiroptical_spectrum(
            restricted, E, grid, mode="absorption", g_intensity_threshold=0
        )
        assert ab["weights"][0] == ab["weights"][1] == 0.5
        assert np.trapezoid(ab["intensity"], grid) == pytest.approx(expected, rel=1e-12)
        np.testing.assert_allclose(ab["differential"], ab["intensity"])
        assert np.all(np.isfinite(ab["g_spectrum"]))
    emission = synthesize_chiroptical_spectrum(lines, E, grid, initial_indices=[2])
    assert np.trapezoid(emission["intensity"], grid) == pytest.approx(2 * A, rel=1e-12)
    partial = synthesize_chiroptical_spectrum(
        first, E, grid, populations=[0, 0.75, 0.25]
    )
    assert np.trapezoid(partial["intensity"], grid) == pytest.approx(A / 4, rel=1e-12)
    assert radiative_lifetimes(lines, energies_ha=E)[2] == pytest.approx(
        1 / (2 * A), rel=1e-12
    )
    assert radiative_lifetimes(first)[2] == pytest.approx(1 / A, rel=1e-12)
    with pytest.raises(ValueError, match="incomplete"):
        radiative_lifetimes(first, energies_ha=E)
    with pytest.raises(ValueError, match="missing"):
        radiative_lifetimes(lines, upper_indices=[1])


def test_c10_degenerate_subspace_rotation_and_dark_state_weight():
    E = [0, 0, 0.1]
    grid = np.linspace(350, 550, 2001)
    C = np.eye(3, dtype=complex)
    C[:2, :2] = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)
    C[2, 2] = np.exp(1j * 0.7)
    rotated = _toy_lines(C)
    assert rotated[1].dipole_strength == 0
    assert radiative_lifetimes(rotated[1:])[2] == float("inf")
    for mode, states in [("absorption", [0, 1]), ("emission", [2])]:
        spectra = [
            synthesize_chiroptical_spectrum(
                lines,
                E,
                grid,
                mode=mode,
                initial_indices=states,
                lineshape="lorentzian",
            )
            for lines in [_toy_lines(np.eye(3)), rotated]
        ]
        for key in ("intensity", "differential", "g_spectrum"):
            np.testing.assert_allclose(spectra[0][key], spectra[1][key], rtol=1e-13)


def test_invalid_states_and_synthesis_inputs(h_workspace):
    _, orbs, bsp = h_workspace
    for labels in [[(1, -1, 3)], [(1, -1, 0)], [(1, -1, 1)] * 2]:
        with pytest.raises(ValueError, match="spinor"):
            dipole_matrices_jj(orbs, bsp, labels)
    with pytest.raises(ValueError, match="norm"):
        dipole_matrices_jj(
            {(1, -1): tuple(np.zeros_like(v) for v in orbs[1, -1])}, bsp, [(1, -1, 1)]
        )
    with pytest.raises(ValueError, match="orthonormal"):
        _toy_lines(2 * np.eye(3))
    for options in [
        dict(lower_indices=[-1]),
        dict(upper_indices=[2, 2]),
        dict(min_omega_ha=-1),
    ]:
        with pytest.raises(ValueError):
            _toy_lines(np.eye(3), **options)

    lines = _toy_lines(np.eye(3))
    E = [0, 0, 0.1]
    grid = [350, 500]
    with pytest.raises(ValueError, match="sequence"):
        synthesize_chiroptical_spectrum(iter(lines), E, grid, mode="absorption")
    for options in [
        {},
        dict(initial_indices=[]),
        dict(initial_indices=[2, 2]),
        dict(initial_indices=[3]),
        dict(initial_indices=[2], populations=[0, 0, 1]),
        dict(populations=[1, 1, 1]),
        dict(populations=[-1, 1, 1]),
        dict(populations=[1]),
        dict(initial_indices=[2], fwhm_nm=np.nan),
        dict(initial_indices=[2], temperature_K=0),
        dict(initial_indices=[2], g_intensity_threshold=-1),
    ]:
        with pytest.raises(ValueError):
            synthesize_chiroptical_spectrum(lines, E, grid, **options)
    for bad_lines, bad_E, bad_grid in [
        (lines + lines, E, grid),
        (lines, [0, 0, 0.2], grid),
        (lines, E, [0, 100]),
        (lines, E, grid[::-1]),
        (lines, E, [np.nan]),
    ]:
        with pytest.raises(ValueError):
            synthesize_chiroptical_spectrum(
                bad_lines, bad_E, bad_grid, mode="absorption"
            )


def test_c11_crystal_field_and_cartesian_signs(h_workspace):
    """A distant unit charge projects the electric dipole onto its direction."""
    _, orbs, bsp = h_workspace
    spinors = [(n, k, m) for n, k in orbs for m in _m2_values(twoj(k))]
    mu, m = dipole_matrices_jj(orbs, bsp, spinors)
    # For all r in the radial box, the k=1 term of -1/|r-R| is
    # -r dot Rhat / R². An oblique direction detects conjugation errors.
    direction = np.array([2, -3, 4]) / np.sqrt(29)
    radius = 2 * bsp["t"][-1]
    cf = point_charge_matrix(
        orbs,
        bsp,
        spinors,
        [(1, radius * direction)],
        (0, 0, 0),
        kmax=1,
        include_odd=True,
    )
    assert np.max(np.abs(cf.imag)) > 0
    np.testing.assert_allclose(
        cf * radius**2, np.einsum("a,aij->ij", direction, mu), rtol=1e-12, atol=1e-14
    )
    # For the s doublet m = -alpha*sigma/2 to leading order.
    up, dn = spinors.index((1, -1, 1)), spinors.index((1, -1, -1))
    np.testing.assert_allclose(
        m[:, up, dn], -0.5 * ALPHA * np.array([1, -1j, 0]), rtol=1e-4, atol=0
    )


def test_c12_local_coulomb_degenerate_parity_mixture(h_workspace):
    """Signed complex amplitudes in a common point-Coulomb potential."""
    res, orbs, bsp = h_workspace
    e = res.orbital_energies
    # Dirac 2s1/2 and 2p1/2 are degenerate up to the radial discretization.
    assert abs(e["2s1/2"] - e["2p1/2"]) < 1e-9
    E = [e["1s1/2"], e["2p1/2"]]
    spinors = [(n, k, m) for n, k in [(1, -1), (2, -1), (2, 1)] for m in [-1, 1]]
    C = np.zeros((6, 2), complex)
    C[:2, 0] = np.array([1, 1j]) / np.sqrt(2)
    C[2:, 1] = np.array([1, 1, 1j, 1j]) / 2
    length, velocity = [
        radiative_transitions_jj(E, C, orbs, bsp, spinors, gauge=gauge)[0]
        for gauge in ("length", "velocity")
    ]
    assert abs(length.rotatory_strength) > 1e-10
    np.testing.assert_allclose(velocity.mu_vec, length.mu_vec, rtol=1e-8, atol=0)
    np.testing.assert_array_equal(velocity.m_vec, length.m_vec)
    assert velocity.rotatory_strength == pytest.approx(
        length.rotatory_strength, rel=1e-8, abs=0
    )
