"""Independent radial multipole gates. Polynomial on a two-bohr box."""

import numpy as np
import pytest

from atomx.methods.csf.crystal_field import (
    build_cf_operator,
    crystal_field_matrix,
    point_charge_bkq,
    point_charge_matrix,
)

S, P = (1, -1), (2, 1)
SPIN = [(*S, 1), (*P, 1), (*S, -1), (*P, -1)]
BSP = {"ns": 2, "ks": 2, "t": np.array([0.0, 0.0, 2.0, 2.0])}
SITE = (0.0, 0.0, 0.0)
# P and Q proportional to r. Normalized cross density = 3 r² / 8.
ORBS = {
    key: (np.array([0.0, c]), np.array([0.0, -0.5 * c]))
    for key, c in ((S, 2.0), (P, 3.0))
}


@pytest.mark.parametrize("radius", [0.81, 2.0, 4.5])
def test_axial_split_including_exterior_and_angular_sign(radius):
    field = point_charge_matrix(
        ORBS, BSP, SPIN, [(1.0, (0.0, 0.0, radius))], SITE, include_odd=True
    )
    integral = radius**2 / 4 + radius * (2 - radius) if radius < 2 else 4 / radius**2
    # <s,+|cos(theta)|p,+> = -1/3 and the electron charge supplies -1.
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 0] = integral / 8
    expected[2, 3] = expected[3, 2] = -integral / 8
    np.testing.assert_allclose(field, expected, atol=1e-14, rtol=2e-13)


def test_interior_limit_and_inversion_do_not_bias_complex_amplitudes():
    charges = [(-1.0, [2.0, 1.0, -2.0]), (2.0, [1.0, -3.0, 4.0])]
    coeff = point_charge_bkq(charges, SITE, r_inside=2.0, include_odd=True)
    # Analytical interior moment <r> = 3/2.
    cf = build_cf_operator(
        ORBS,
        None,
        2,
        2,
        coeff,
        radial=lambda a, b, k: 3 * 2**k / (k + 3),
        hermiticity="strict",
    )
    canonical = crystal_field_matrix(cf, SPIN)
    assert abs(canonical.imag).max() > 1e-3
    # Rephasing the ket rotates the nonzero complex cross terms.
    orbs = {**ORBS, P: tuple(1j * x for x in ORBS[P])}
    phase = np.array([1.0, 1j, 1.0, 1j])
    actual = point_charge_matrix(orbs, BSP, SPIN, charges, SITE, include_odd=True)
    np.testing.assert_allclose(
        actual, phase[:, None].conj() * canonical * phase, atol=1e-14
    )
    both = charges + [(q, -np.asarray(x)) for q, x in charges]
    for ligands, odd in [(charges, False), (both, True), ([(1.0, SITE)], True)]:
        h = point_charge_matrix(ORBS, BSP, SPIN, ligands, SITE, include_odd=odd)
        np.testing.assert_allclose(h, 0.0, atol=1e-14)


def test_malformed_physical_inputs():
    for inputs in ([], [SPIN[0]] * 2, [(1, -1, 0)]):
        with pytest.raises(ValueError):
            point_charge_matrix(ORBS, BSP, inputs, [], SITE)
    for charge in [(1j, SITE), (1.0, [0.0, np.nan, 1.0]), (np.inf, SITE)]:
        with pytest.raises(ValueError):
            point_charge_matrix(ORBS, BSP, SPIN, [charge], SITE)
    with pytest.raises(ValueError, match="norm"):
        zero = (np.zeros(2), np.zeros(2))
        point_charge_matrix(
            {**ORBS, S: zero}, BSP, SPIN, [(1.0, (1.0, 1.0, 1.0))], SITE
        )
    with pytest.raises(ValueError, match="Hermitian"):
        cf = build_cf_operator(
            ORBS, None, 2, 2, {(1, 1): 1.0}, radial=lambda *args: 1.0, hermiticity="off"
        )
        crystal_field_matrix(cf, SPIN)


@pytest.mark.parametrize("radius", [0.81, 2.0, 4.5])
def test_monopole_is_not_constant_inside_box(radius):
    # Normalized rho=3*r^2/8, electron potential of a unit positive charge.
    h = point_charge_matrix(
        ORBS,
        BSP,
        SPIN,
        [(1.0, (radius, 0.0, 0.0))],
        SITE,
        kmax=0,
        include_monopole=True,
    )
    want = (
        1 / radius if radius >= 2 else (3 / 8) * (radius**2 / 3 + (4 - radius**2) / 2)
    )
    np.testing.assert_allclose(h, -want * np.eye(4), atol=1e-14, rtol=1e-13)


@pytest.mark.parametrize("method", ["python", "numba"])
def test_odd_rank_enters_real_ci_without_silent_phase_loss(method):
    from atomx.methods.dirac_fock import DFSolver, Subshell
    from atomx.physics.csf.sparse_ci import assemble_sparse_hamiltonian

    solver = DFSolver(
        Z=1,
        subshells=[Subshell(n=n, kappa=k, occupation=0.0) for n, k in (S, P)],
        ns=40,
        ks=7,
        starting_potential="coulomb",
    )
    res = solver.solve()
    orbs = {key: orb[:2] for key, orb in res.orbitals_by_subshell().items()}

    def build(op):
        return assemble_sparse_hamiltonian(
            [1 << i for i in range(4)],
            SPIN,
            orbs,
            solver.bsp_data,
            1,
            40,
            method=method,
            one_body_m_delta=op,
        ).toarray()

    def field(pos):
        return point_charge_matrix(
            orbs, solver.bsp_data, SPIN, [(1.0, pos)], SITE, include_odd=True
        )

    axial = field((0.0, 0.0, 2.0))
    assert abs(axial[0, 1]) > 1.0e-5
    np.testing.assert_allclose(
        build(lambda a, b: axial[a, b]) - build(None), axial, atol=1e-13
    )
    other = field((0.0, 2.0, 0.0))
    assert abs(other.imag).max() > 1.0e-5
    with pytest.raises(ValueError, match="finite real"):
        build(lambda a, b: other[a, b])
