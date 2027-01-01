"""Keep the full O network in the metric and in both Coulomb contractions."""

import numpy as np
import pytest

from docs.branch_physics import ce_aimp, ce_environment, ce_outer
from docs.branch_physics import ce_interion as ci


def test_joint_metric_and_penalty_covariance():
    rng = np.random.default_rng(12)
    c = rng.normal(size=(9, 6))
    s = rng.normal(size=(9, 9))
    s = s.T @ s + np.eye(9)
    b = np.diag(np.arange(1, 7.0))
    p, k, _ = ci.orthogonalize(c, s, b)
    u = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    q, z, _ = ci.orthogonalize(c @ u, s, u.T @ b @ u)
    np.testing.assert_allclose(p, q, atol=1e-12, rtol=0)
    np.testing.assert_allclose(k, z, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        c @ np.linalg.solve(c.T @ s @ c, c.T), p, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(p @ s @ c, c, atol=1e-12, rtol=0)
    assert np.trace(p @ s) == pytest.approx(6)
    for bad in (c * 0, c * 1j):
        with pytest.raises(ValueError):
            ci.orthogonalize(bad, s, b)


@pytest.mark.parametrize("basis", ce_aimp.OXYGEN)
def test_all_pairs_against_independent_shell_tensor(basis):
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    shape, _ = ce_outer.structure("common")
    xyz = ce_aimp.centers(shape, 8)
    with lib.with_omp_threads(1):
        o, d, b, b0, audit = ci.exterior(shape, basis, xyz)
        assert audit["electrons"] == pytest.approx(80)
        assert audit["independent_defect"] > 1e-3 and audit["defect"] < 1e-11
        assert np.linalg.norm(b - b0) > 1e-4
        m = gto.M(atom="He .31 -.1 .23", basis="cc-pvdz", verbose=0)
        (v, w), _ = ci.direct(m, o, d, xyz, 1, reduce=False)
        both = m + o
        dm = np.zeros((both.nao, both.nao))
        dm[m.nao :, m.nao :] = d
        j, k = scf.hf.get_jk(both, dm)
        np.testing.assert_allclose(v, 2 * j[: m.nao, : m.nao], atol=2e-11, rtol=0)
        np.testing.assert_allclose(w, -k[: m.nao, : m.nao], atol=2e-11, rtol=0)
        with pytest.raises(ValueError):
            ci.direct(m, o, d, xyz[::-1], 1, reduce=False)


def test_orbit_multiplicity_and_independent_penalty():
    pytest.importorskip("pyscf")
    from pyscf import lib

    shape, _ = ce_outer.structure("common")
    with lib.with_omp_threads(1):
        m = ce_environment.molecule(shape[4][:8], oxygen_basis="sto-3g")
        dense, e, _ = ci.field(m, shape, "cc-pvdz", 8, 1, reduce=False)
        op, n, _ = ci.field(m, shape, "cc-pvdz", 8, 2)
        assert n == pytest.approx(e)
        np.testing.assert_allclose(op, dense, atol=2e-10, rtol=0)
        old = ce_aimp.terms(m, shape, "cc-pvdz", 8)[0]
        np.testing.assert_allclose(op[3], old[2], atol=1e-11, rtol=0)
        for size in (32, 64):
            jobs = ci._plan(ce_aimp.centers(shape, size), True)
            assert sum((b - a) * w for _, a, b, w in jobs) == size**2


@pytest.mark.parametrize("basis", ce_aimp.OXYGEN)
def test_reduction_precondition_on_actual_exteriors(basis):
    """Reduced pair counting is valid only for D2-invariant AO densities."""
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        shape, _ = ce_outer.structure("common")
        xyz = ce_aimp.centers(shape, 32)
        mol, p, b, b0, _ = ci.exterior(shape, basis, xyz)
        _, sc, labels = ci.ce_ground._basis(mol)
        for v in (p, b, b0):
            u = sc.T @ v @ sc
            assert np.linalg.norm(u[labels[:, None] != labels]) < 1e-10
