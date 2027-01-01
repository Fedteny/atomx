"""Independent orbital metric, radial phase and signed angular controls."""

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from atomx.methods.csf.crystal_field import (
    _Y_kq,
    build_cf_operator,
    crystal_field_matrix,
)
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from docs.branch_physics import ce, ce_project

pytest.importorskip("pyscf")
from pyscf import gto, lib, scf, symm


@pytest.fixture(scope="module")
def references():
    # A small asymmetric environment makes f-d interference nonzero.
    with lib.with_omp_threads(1):
        refs = []
        for tail in ("", "; He 3 0 1; He 0 4 1"):
            mol = gto.M(
                atom="Ce 0 0 0" + tail,
                charge=4,
                basis={"Ce": "stuttgart rsc", "He": "6-31g"},
                ecp={"Ce": "stuttgart rsc"},
                unit="bohr",
                verbose=0,
            )
            mf = scf.RHF(mol).density_fit(auxbasis="weigend")
            mf.chkfile = None
            refs.append(mf.run(conv_tol=1e-11))
        yield refs


def test_projection_matches_fock_and_is_invariant_to_orbital_rotations(references):
    gas, cluster = references
    cg, cc, parts, report = ce_project.project(gas, cluster)
    assert 0 < report["min_retained_norm2"] < 0.99
    assert report["metric_residual"] < 1e-11
    assert all(np.linalg.norm(a[:7, 7:]) > 1e-3 for a in parts.values())
    for mf, active in zip(references, [cg, cc], strict=True):
        s = mf.get_ovlp()
        np.testing.assert_allclose(active.T @ s @ active, np.eye(12), atol=1e-12)
        np.testing.assert_allclose(mf.make_rdm1() @ s @ active, 0, atol=1e-12)
    expected = cc.T @ cluster.get_fock() @ cc - cg.T @ gas.get_fock() @ cg
    np.testing.assert_allclose(sum(parts.values()), expected, atol=2e-12, rtol=0)
    rng = np.random.default_rng(53)
    rotated = []
    for mf in references:
        copy = mf.copy()
        c = mf.mo_coeff.copy()
        for val in [0, 2]:
            mask = mf.mo_occ == val
            n = mask.sum()
            c[:, mask] = c[:, mask] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
        copy.mo_coeff = c
        rotated.append(copy)
    g2, c2, p2, _ = ce_project.project(*rotated)
    np.testing.assert_allclose(g2, cg, atol=2e-12, rtol=0)
    np.testing.assert_allclose(c2, cc, atol=2e-12, rtol=0)
    for k in parts:
        np.testing.assert_allclose(p2[k], parts[k], atol=2e-12, rtol=0)


def test_zero_host_and_constant_potential(references):
    gas, cluster = references
    cg, cc, same, _ = ce_project.project(gas, gas)
    np.testing.assert_allclose(cc, cg, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sum(same.values()), 0, atol=1e-12)
    shifted = cluster.copy()
    shifted.get_hcore = lambda *args: cluster.get_hcore() + 0.4 * cluster.get_ovlp()
    _, _, base, _ = ce_project.project(gas, cluster)
    _, _, changed, _ = ce_project.project(gas, shifted)
    for k in base:
        delta = 0.4 * np.eye(12) if k == "electrostatic" else 0
        np.testing.assert_allclose(changed[k] - base[k], delta, atol=1e-12, rtol=0)
    shifted.converged = False
    with pytest.raises(ValueError, match="converged"):
        ce_project.project(gas, shifted)


def test_lift_agrees_with_native_complex_odd_and_even_multipoles():
    # Integrate a real angular field on the sphere in PySCF tesseral order.
    z, w = np.polynomial.legendre.leggauss(10)
    phi, theta = np.meshgrid(np.arange(25) * 2 * np.pi / 25, np.arccos(z))
    xyz = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
        axis=-1,
    )
    shells = symm.sph.real_sph_vec(xyz.reshape(-1, 3), 3)
    y = np.vstack([shells[3], shells[2]])
    b = {
        (1, 1): 0.2j,
        (2, 1): 0.3,
        (3, 2): -0.1j,
        (4, 3): 0.1,
        (5, 5): 0.4j,
        (6, 3): 0.2,
    }
    b.update({(k, -q): (-1) ** q * np.conj(x) for (k, q), x in b.items()})
    v = sum(
        x * _Y_kq(k, q, theta, phi) * np.sqrt(4 * np.pi / (2 * k + 1))
        for (k, q), x in b.items()
    )
    scalar = (y * (v.real * w[:, None] * 2 * np.pi / 25).ravel()) @ y.T
    assert np.linalg.norm(scalar[:7, 7:]) > 0.1
    bsp = prepare_bspline_data(make_knots(20, 5, 0.01, 15), 20, 5)
    signs = dict(zip(ce.KEYS, [-1, 1, -1, -1], strict=True))
    orbs = {k: (np.full(20, s), np.zeros(20)) for k, s in signs.items()}
    lifted = ce_project.lift(scalar, orbs, bsp)
    op = build_cf_operator(
        orbs,
        bsp,
        58,
        20,
        {k: x * HARTREE_CM1 for k, x in b.items()},
        radial=lambda a, b, k: signs[a] * signs[b],
        hermiticity="strict",
    )
    np.testing.assert_allclose(
        lifted, crystal_field_matrix(op, ce.SPIN), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(lifted), np.repeat(np.linalg.eigvalsh(scalar), 2), atol=1e-13
    )
    with pytest.raises(ValueError, match="real symmetric"):
        ce_project.lift(np.triu(scalar), orbs, bsp)


def test_singular_occupied_projection_rejected():
    with pytest.raises(ValueError, match="loses"):
        ce_project._exclude(np.eye(3), np.eye(3), np.eye(3)[:, :1])


def _native_signs():
    length = 40.0
    bsp = prepare_bspline_data(make_knots(60, 9, 0.01, length), 60, 9, n_gauss=18)
    orbs = {
        key: (np.full(60, sign / np.sqrt(length)), np.zeros(60))
        for key, sign in zip(ce.KEYS, [-1, 1, -1, -1], strict=True)
    }
    return orbs, bsp


def test_direct_dipole_matches_signed_angular_and_radial_length(references):
    from atomx.properties.transitions.chiroptical import dipole_matrices_jj

    gas, cluster = references
    cg, _, _, _ = ce_project.project(gas, cluster)
    orbs, bsp = _native_signs()
    actual = ce_project._dipole(gas, cg, orbs, bsp)
    # Extract pure angular factors from common, constant normalized P.
    reference, _ = dipole_matrices_jj(orbs, bsp, ce.SPIN)
    reference /= bsp["t"][-1] / 2
    # Independently integrate r^3 R_4f R_5d in bohr from the m=0 axis.
    r, w = bsp["gr"].ravel(), bsp["grw"].ravel()
    z = gas.mol.eval_gto("GTOval_sph", np.outer(r, [0, 0, 1])) @ cg[:, [3, 9]]
    reduced = np.dot(w * r**3, z[:, 0] * z[:, 1]) * (4 * np.pi / np.sqrt(35))
    assert reduced > 0
    np.testing.assert_allclose(actual, reference * reduced, rtol=0, atol=1e-12)
    assert np.array_equal(
        np.sign(ce_project.radial_overlap(gas, cg, orbs, bsp)), [-1, 1, -1, -1]
    )


def test_dipole_pair_weights_translation_and_rotations(references):
    from scipy.linalg import block_diag

    gas, cluster = references
    _, active, _, _ = ce_project.project(gas, cluster)
    orbs, bsp = _native_signs()
    e = np.r_[np.arange(7) * 0.001, 0.12 + np.arange(5) * 0.01]
    scalar = np.diag(e)
    h = ce_project.lift(scalar, orbs, bsp)
    actual = ce_project.dipole_strength(cluster, active, orbs, bsp, h)
    # For an unresolved spin in a scalar field, the pair average reduces
    # to the strength of each spatial transition with no extra multiplicity.
    r = cluster.mol.intor_symmetric("int1e_r", comp=3)
    amplitudes = active[:, 0] @ r @ active[:, 7:]
    expected = (2 / 3) * (e[7:] - e[0]) * np.sum(amplitudes**2, axis=0)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    moved = cluster.copy()
    shifted = cluster.mol.atom_coords() + np.array([1.0, 2.0, 3.0])
    moved.mol = cluster.mol.set_geom_(shifted, unit="Bohr", inplace=False)
    np.testing.assert_allclose(
        ce_project.dipole_strength(moved, active, orbs, bsp, h),
        actual,
        atol=1e-12,
        rtol=0,
    )
    rng = np.random.default_rng(58)
    u = block_diag(*(np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (7, 5)))
    rotated = ce_project.lift(u.T @ scalar @ u, orbs, bsp)
    np.testing.assert_allclose(
        ce_project.dipole_strength(cluster, active @ u, orbs, bsp, rotated),
        actual,
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ValueError, match="Kramers"):
        ce_project.dipole_strength(cluster, active, orbs, bsp, np.diag(np.arange(24)))
