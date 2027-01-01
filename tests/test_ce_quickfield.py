"""Full Cartesian dipoles and four-index AO references for the CeO8 solver."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from docs.branch_physics import ce_bath, ce_modes
from docs.branch_physics import ce_quickfield as quick


def _points(seed):
    # In local Cartesian coordinates a generic orbit carries three independent
    # vector components. Each pair on an axis has just one (longitudinal).
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    points = np.vstack((signs * [1.7, 2.2, 1.3], 3 * np.eye(3), -3 * np.eye(3)))
    expected = np.zeros((len(points), 3, 6))
    for i in range(3):
        expected[:4, i, i] = signs[:, i] / 2
        expected[[4 + i, 7 + i], i, 3 + i] = np.array([1, -1]) / np.sqrt(2)
    order = np.random.default_rng(seed).permutation(len(points))
    axes = ce_modes._AXES
    return points[order] @ axes, (axes.T @ expected[order]).reshape(-1, 6)


@pytest.mark.parametrize("seed", [4, 12, 713])
def test_shuffled_orbits_and_axis_stabilizers(seed):
    points, v = _points(seed)
    # A vector at the origin is fixed by all rotations only if it is zero.
    u = quick.invariant(np.vstack((points, np.zeros(3))))
    assert u.shape == (33, 6)
    np.testing.assert_allclose(u.T @ u, np.eye(6), atol=1e-14, rtol=0)
    np.testing.assert_allclose(u[-3:], 0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(u[:-3] @ u[:-3].T, v @ v.T, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="incomplete"):
        quick.invariant(points[:-1])


def _problem():
    points, v = _points(38)
    cage = np.array(list(product((-0.4, 0.4), repeat=3)))
    sites = np.vstack((cage, points))
    # The real center selector removes the eight explicit ions. No images
    # enter this finite synthetic bath within 0.75 conventional cells.
    shape = (24.0, sites, np.full(len(sites), -2), cage)
    a = ce_bath._dipoles(points, 0.6)
    rng = np.random.default_rng(407)
    const = v @ rng.normal(size=6)
    perp = rng.normal(size=len(a))
    perp -= v @ (v.T @ perp)
    return shape, a, const, v, perp


def test_reject_noninvariant_source_and_hessian():
    shape, a, const, v, perp = _problem()
    leak = np.outer(perp, v[:, 0])
    for h, s in ((a, const + perp), (a + 0.01 * (leak + leak.T), const)):
        with pytest.raises(ValueError, match="breaks D2"):
            quick.reduced(shape, (h, s, v, None, None))


def test_reaction_field_matches_full_linear_solve():
    pytest.importorskip("pyscf")
    shape, a, const, v, perp = _problem()
    rng = np.random.default_rng(200)
    c = np.array([1.0, -2.0, 1.0]) / np.sqrt(6.0)
    dm = 2 * np.outer(c, c)
    i, j = np.tril_indices(len(dm))
    p = dm[i, j] * np.where(i == j, 1.0, 2.0)
    # Individual AO fields transform outside the scalar sector. Only their
    # density contraction is invariant, including signed off-diagonal terms.
    field = v @ rng.normal(size=(6, len(p)))
    field += np.outer(perp, np.array([p[1], -p[0], 0, 0, 0, 0]))
    l = np.linalg.cholesky(a)
    full = (a, const, field, np.linalg.solve(l, const), np.linalg.solve(l, field))
    lift, env = quick.reduced(shape, full)
    source = const + field @ p
    exact = np.linalg.solve(a, source)
    small = np.linalg.solve(env.a, env.const + env.field @ p)
    np.testing.assert_allclose(lift @ small, exact, atol=1e-13, rtol=0)
    white = env.u + env.bath @ p
    np.testing.assert_allclose(white @ white, source @ exact, atol=1e-13, rtol=0)
    np.testing.assert_allclose(env.bath.T @ white, field.T @ exact, atol=1e-13, rtol=0)
    env.h = np.diag([-1.0, 2.0, 0.3])
    h = env.h.copy()
    h[i, j] -= field.T @ exact
    h[j, i] = h[i, j]
    host = SimpleNamespace(make_rdm1=lambda: dm, get_hcore=lambda: h)
    audit = quick.verify(env, lift, full, host)
    assert audit["oxygen_count"] == len(a) // 3 and audit["invariant_dimension"] == 6
    assert audit["dipole_residual"] < 1e-13
    assert audit["full_hcore_residual"] < 1e-13
    # A perturbation invisible in the reduced source must fail the full check.
    with pytest.raises(ArithmeticError, match="full reaction field"):
        quick.verify(env, lift, (a, const + perp, *full[2:]), host)
    h[1, 1] += 0.05
    with pytest.raises(ArithmeticError, match="full reaction field"):
        quick.verify(env, lift, full, host)


@pytest.mark.parametrize("naux", [1, 16, 33])
def test_ao_audit_matches_explicit_four_index_contraction(naux):
    pytest.importorskip("pyscf")
    n = 7
    rng = np.random.default_rng(542 + naux)
    raw = rng.normal(size=(naux, n, n))
    b = (raw + raw.transpose(0, 2, 1)) / 2
    i, j = np.tril_indices(n)
    packed = b[:, i, j].copy()
    packed.flags.writeable = False
    # A real closed shell in a nonorthogonal AO basis (S = L L.T).
    x = rng.normal(size=(n, n))
    l = np.linalg.cholesky(np.eye(n) + x @ x.T)
    q, _ = np.linalg.qr(rng.normal(size=(n, 3)))
    c = np.linalg.solve(l.T, q)
    d = 2 * c @ c.T
    eri = np.einsum("pij,pkl->ijkl", b, b)
    expected_j = np.einsum("ijkl,kl->ij", eri, d)
    expected_k = np.einsum("iklj,kl->ij", eri, d)
    with ThreadPoolExecutor(2) as pool:
        j, k = quick.audit_jk(packed, d, c, pool)
        np.testing.assert_allclose(j, expected_j, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(k, expected_k, rtol=1e-13, atol=1e-13)
        for df, dm in [
            (packed[:, :-1], d),
            (packed, d / 2),
            (packed.astype(complex), d),
        ]:
            with pytest.raises(ValueError, match="unmatched"):
                quick.audit_jk(df, dm, c, pool)
