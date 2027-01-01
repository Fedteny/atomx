"""Independent full diagonalization of the restricted propagator."""

import numpy as np
import pytest

from docs.branch_physics import ce_pauli_bound as bound


def test_schur_bounds_on_two_orders_with_opposite_signs():
    rng = np.random.default_rng(32)
    no, nv = 2, 3
    mask = np.broadcast_to(
        (np.arange(no + nv) < no)[None, :, None], (2, no + nv, no * nv)
    ).ravel()
    n = len(mask)
    poles = rng.uniform(0.3, 3.0, size=n) * np.where(mask, -1.0, 1.0)
    roots = np.array([-0.19, 0.03, 0.26])
    tails = np.zeros((len(roots), n))
    corrections = {}
    for sector, indices in (("holes", mask), ("particles", ~mask)):
        d = poles[indices]
        allowed = np.linalg.qr(rng.normal(size=(len(d), len(d) // 2)))[0]
        h = allowed.T @ (d[:, None] * allowed)
        val, rot = np.linalg.eigh(h)
        u = allowed @ rot
        shift = []
        for i, x in enumerate(roots):
            b = allowed @ rng.normal(size=allowed.shape[1])
            y = b / (x - d)
            tails[i, indices] = y - allowed @ (allowed.T @ y)
            shift.append(np.sum((b @ u) ** 2 / (x - val)) - b @ y)
        corrections[sector] = np.array(shift)
    report = bound.limits(roots, poles, tails, no, nv)
    for sector, sign in (("particles", 1), ("holes", -1)):
        y = report[sector]
        assert np.all(y["min_Ha"] < sign * corrections[sector])
        assert np.all(y["max_Ha"] > sign * corrections[sector])
    net = corrections["particles"] + corrections["holes"]
    assert np.all(report["lower_Ha"] < net)
    assert np.all(report["upper_Ha"] > net)


def test_zero_width_cases_and_failures():
    p = np.array([-2.0, 1.0, -2.0, 1.0])
    r = np.zeros(1)
    q = np.array([[2.0, 1.0, 1.0, 3.0]])
    # Exactly constant denominators saturate both inequalities.
    report = bound.limits(r, p, q, 1, 1)
    assert report["lower_Ha"] == report["upper_Ha"] == [0.0]
    zero = bound.limits(r, p, q * 0.0, 1, 1)
    assert zero["holes"]["min_Ha"] == zero["particles"]["max_Ha"] == [0.0]
    with pytest.raises(ValueError, match="complete real"):
        bound.limits(r, p, q.astype(complex), 1, 1)
    with pytest.raises(ValueError, match="open central"):
        bound.limits(np.ones(1), p, q, 1, 1)
    with pytest.raises(ValueError, match="open central"):
        bound.limits(r, p, q * np.nan, 1, 1)


def test_collective_to_pair_projection_and_signed_shift():
    from docs.branch_physics import ce_permutation as perm

    no, nv = 2, 3
    nph = no * nv
    nmo = no + nv
    n = 2 * nmo * nph
    rng = np.random.default_rng(719)
    matrices = [
        (spin, np.arange(nph), np.linalg.qr(rng.normal(size=(nph, nph)))[0])
        for spin in (0, 1)
    ]
    # Transform each basis direction back by an explicit Kronecker product.
    transform = np.block(
        [
            [np.kron(np.eye(nmo), matrices[0][2]), np.zeros((n // 2,) * 2)],
            [np.zeros((n // 2,) * 2), np.kron(np.eye(nmo), matrices[1][2])],
        ]
    )
    basis = np.eye(n).reshape(2, nmo, no, nv, n).transpose(0, 4, 1, 2, 3)
    crossed = perm._exchange(basis).transpose(0, 2, 3, 4, 1).reshape(n, n)
    pi = (np.eye(n) - transform.T @ crossed @ transform) * 0.5
    values, vectors = np.linalg.eigh(pi)
    allowed = vectors[:, values > 0.5]
    assert allowed.shape == (n, n // 2)
    sign = np.broadcast_to(
        np.where(np.arange(nmo)[None, :, None] < no, -1.0, 1.0), (2, nmo, nph)
    )
    poles = (sign * rng.uniform(0.7, 4.0, size=sign.shape)).ravel()
    roots = np.array([-0.31, 0.1])
    center = np.array([[0.6, 0.8], [-0.8, 0.6]])
    legs = rng.normal(size=(len(roots), n)) @ pi
    b = perm._bounds(roots, center, legs, poles, matrices, no, nv)
    shift = []
    for col, x in enumerate(roots):
        source = legs.T @ center[:, col]
        h = allowed.T @ ((x - poles)[:, None] * allowed)
        full = allowed @ np.linalg.solve(h, allowed.T @ source)
        shift.append(source @ (full - source / (x - poles)))
    assert np.all(np.array(shift) > b["lower_Ha"])
    assert np.all(np.array(shift) < b["upper_Ha"])
