"""Independent checks for the static differential Ce:YAG reaction field."""

from copy import copy

import numpy as np
import pytest

from docs.branch_physics.ce_response import screen, sensitivity, terms

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, scf


def _rhf(atom, charge):
    mol = gto.M(atom=atom, charge=charge, basis="sto-3g", verbose=0)
    return scf.RHF(mol).density_fit().run(conv_tol=1e-13)


def _eri(mf):
    """Four-index Coulomb interaction for the same DF metric."""
    n = len(mf.mo_energy)
    eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False)
    return eri.reshape(n, n, n, n)


def test_two_level_closed_shell():
    # HeH+ breaks inversion symmetry, so (vv|ov) is nonzero.
    mf = _rhf("He 0 0 0; H 0 0 1", 1)
    v = _eri(mf)
    k = v[0, 1, 0, 1]
    source = v[1, 1, 0, 1]
    assert abs(source) > 1e-3
    # Static polarizability of both electrons times the field seen by the
    # transition after including its own induced Hartree field.
    alpha = 4 / (mf.mo_energy[1] - mf.mo_energy[0] + 4 * k)
    sigma, full, sex, report = terms(mf, mf.mo_coeff[:, 1:])
    assert report["dyson_scaled_residual"] < 1e-12
    assert sigma.item() == pytest.approx(-0.5 * alpha * source**2, abs=1e-13)
    assert sex.item() == pytest.approx(alpha * k**2, abs=1e-13)
    assert full.item() == pytest.approx(sigma.item() - 0.5 * sex.item(), abs=1e-13)


@pytest.fixture(scope="module")
def lih():
    return _rhf("Li 0 0 0; H 0.1 0.2 1.5", 0)


def _particle_hole_reference(mf, u, outer=0, factor=None):
    """Solve in excitation coordinates, then project the explicit 4-index W."""
    v = _eri(mf) + outer
    n = len(v)
    occupied = np.flatnonzero(mf.mo_occ)
    empty = np.flatnonzero(mf.mo_occ == 0)
    i, a = np.repeat(occupied, len(empty)), np.tile(empty, len(occupied))
    gaps = mf.mo_energy[a] - mf.mo_energy[i]
    # Scale one side of the full response equation, independently of the
    # symmetric square-root representation used by the auxiliary solver.
    weights = 1 if factor is None else factor[a, None]
    hessian = np.diag(gaps) + 4 * weights * v[i, a][:, i, a]
    coupling = v[i, a].reshape(len(i), n * n)
    wc = -4 * coupling.T @ np.linalg.solve(hessian, weights * coupling)
    wc = wc.reshape(n, n, n, n) + outer

    def project(p):
        return u.T @ np.einsum("abcd,bc->ad", wc, p) @ u

    return (
        0.5 * project(u @ u.T),
        0.5 * project(np.eye(n)),
        -project(np.diag(mf.mo_occ / 2)),
    )


def test_particle_hole_reference_and_rotations(lih):
    mf = lih
    rng = np.random.default_rng(1234)
    u = np.zeros((len(mf.mo_occ), 3))
    u[mf.mo_occ == 0] = np.linalg.qr(rng.normal(size=(4, 3)))[0]
    active = mf.mo_coeff @ u
    expected = _particle_hole_reference(mf, u)
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    values = terms(mf, active)
    rotated = terms(mf, active @ rot)
    for direct, measured, changed in zip(
        expected, values[:3], rotated[:3], strict=True
    ):
        assert np.linalg.norm(np.tril(direct, -1)) > 1e-5
        np.testing.assert_allclose(measured, direct, rtol=0, atol=1e-13)
        np.testing.assert_allclose(changed, rot.T @ direct @ rot, rtol=0, atol=1e-13)
    local, full, exchange, report = values
    assert report["dyson_scaled_residual"] < 1e-12
    assert np.linalg.eigvalsh(local).max() < 0
    assert np.linalg.eigvalsh(full - local).max() < 0
    assert np.linalg.eigvalsh(exchange).min() > 0
    np.testing.assert_allclose(screen(mf, active)[0], local, atol=1e-13, rtol=0)


def test_reject_other_reference_or_active_space(lih):
    mf = copy(lih)
    active = mf.mo_coeff[:, mf.mo_occ == 0]
    with pytest.raises(ValueError, match="S-orthonormal"):
        terms(mf, mf.mo_coeff[:, :1])
    with pytest.raises(ValueError, match="S-orthonormal"):
        terms(mf, active * 2)
    with pytest.raises(ValueError, match="real finite"):
        terms(mf, active * 1j)
    with pytest.raises(ValueError, match="DF-RHF"):
        terms(scf.RHF(mf.mol), active)
    mf.converged = False
    with pytest.raises(ValueError, match="converged"):
        terms(mf, active)
    mf.converged = True
    mf.mo_energy = mf.mo_energy.copy()
    mf.mo_energy[mf.mo_occ == 0] = mf.mo_energy.min()
    with pytest.raises(ValueError, match="gap"):
        terms(mf, active)


def test_coupled_bath_particle_hole_limit(lih):
    mf = lih
    rng = np.random.default_rng(987)
    n = len(mf.mo_occ)
    u = np.eye(n)[:, mf.mo_occ == 0][:, :3]
    active = mf.mo_coeff @ u
    # Build symmetric AO operators, then independently pack and transform.
    field = 0.02 * rng.normal(size=(4, n, n))
    field += field.swapaxes(1, 2)
    r, c = np.tril_indices(n)
    bath = field[:, r, c]
    mo_field = mf.mo_coeff.T @ field @ mf.mo_coeff
    outer = -np.einsum("pab,pcd->abcd", mo_field, mo_field)
    expected = _particle_hole_reference(mf, u, outer)
    outer_only = 0.5 * u.T @ np.einsum("abbc,b->ac", outer, 1 - mf.mo_occ) @ u
    actual = terms(mf, active, bath=bath)
    report = actual[-1]
    assert report["n_bath"] == 4
    assert 0 < report["schur_min"] < 1
    assert report["dyson_scaled_residual"] < 1e-12
    np.testing.assert_allclose(actual[:3], expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(report["bath_only_Ha"], outer_only, rtol=0, atol=1e-13)
    # The induced Hartree field must feed back into the outer response.
    bare = terms(mf, active)
    assert np.linalg.norm(actual[1] + actual[2] - bare[1] - bare[2] - outer_only) > 1e-5
    np.testing.assert_allclose(
        terms(mf, active, bath=0 * bath)[:3], bare[:3], rtol=0, atol=1e-13
    )
    with pytest.raises(ArithmeticError, match="unstable"):
        terms(mf, active, bath=bath * 100)
    for bad in (bath[:, 1:], 1j * bath, bath[:0], bath * np.nan):
        with pytest.raises(ValueError, match="bath"):
            terms(mf, active, bath=bad)


def test_sensitivity_only_changes_particle_hole_weights():
    # A nondegenerate numerical fixture with 13 virtuals. A synthetic 7+5
    # partition exercises the algebra without invoking a Ce spectral target.
    mol = gto.M(atom="O 0 0 0; H .93 .1 0; H -.25 .89 .2", basis="6-31g*", verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13)
    assert len(mf.mo_energy) == 18
    q = np.linalg.qr(np.random.default_rng(765).normal(size=(12, 12)))[0]
    u = np.eye(18)[:, 5:17] @ q
    active = mf.mo_coeff @ u
    before = terms(mf, active)
    matrices, report = sensitivity(mf, active)
    assert report["diagnostic_only"]
    assert report["n_oxygen_occ"] == 5 and report["n_vetoed"] == 60
    assert report["n_ph"] == 65 and report["oxygen_weight_range"][0] > 0.5
    assert report["f_weight_sum"] == pytest.approx(7)
    for name, factor in (
        ("one_f", 1 - (u[:, :7] ** 2).sum(axis=1) / 14),
        ("no_transfer", np.arange(18) == 17),
    ):
        _, coh, exchange = _particle_hole_reference(mf, u, factor=factor)
        assert report[name]["dyson_scaled_residual"] < 1e-12
        np.testing.assert_allclose(matrices[name], coh + exchange, rtol=0, atol=1e-12)
    np.testing.assert_allclose(terms(mf, active)[:3], before[:3], rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="4f"):
        sensitivity(mf, active[:, :11])
    rotated = active.copy()
    rotated[:, 0] = (rotated[:, 0] + mf.mo_coeff[:, -1]) / np.sqrt(2)
    with pytest.raises(ValueError, match="invariant"):
        sensitivity(mf, rotated)
    mf.mo_energy[-1] = mf.mo_energy[-2]
    with pytest.raises(ValueError, match="degenerate"):
        sensitivity(mf, active)


def test_no_oxygen_no_transfer_identity():
    from docs.branch_physics.ce_environment import molecule
    from docs.branch_physics.ce_project import project

    gas = scf.RHF(molecule(None)).density_fit(auxbasis="weigend").run(conv_tol=1e-11)
    active = project(gas, gas)[0]
    values, info = sensitivity(gas, active)
    _, coh, exchange, _ = terms(gas, active)
    assert info["n_oxygen_occ"] == info["n_vetoed"] == 0
    np.testing.assert_allclose(
        values["no_transfer"], coh + exchange, rtol=0, atol=1e-13
    )
