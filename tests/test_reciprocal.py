"""Cubic K-edge checks with unreduced matrices and explicit complex returns."""

from itertools import product

import numpy as np
import pytest

from atomx.scattering import real_space as rs
from atomx.scattering import reciprocal as rec
from scripts import tier2_cu_predict as cu


def fixture():
    # The (2,1,1) orbit couples distinct m and -m representatives.
    xyz = np.array(
        [
            [0, 0, 0],
            *[
                p
                for p in product(range(-2, 3), repeat=3)
                if sum(i * i for i in p) in (1, 2, 3, 6)
            ],
        ]
    )
    rng = np.random.default_rng(77)
    xyz[1:] = rng.permutation(xyz[1:])
    k = np.array([3.1, 4.4])
    d = rng.normal(size=(2, 7, 4)) * [0.13, 0.09, 0.02, 0.001]
    d[0, 0, 1] = 0.0
    return xyz, k, d[:, (xyz**2).sum(axis=1)]


def factor(k, r):
    return np.exp(-0.011 * k**2 * r)


def test_reciprocal_triangle_and_complex_return_against_full_space():
    xyz, k, d = fixture()
    lm = rs._lm(3)
    n = len(lm)
    reps, q = rs._cubic_z_basis(xyz, d, lm)
    vec, perm, g, layout = rec._layout(xyz, lm, reps, q)
    assert np.any(perm != np.arange(len(perm)))
    assert np.any(g.imag != 0)
    assert len(vec) < len(np.unique((xyz[:, None] - xyz).reshape(-1, 3), axis=0)) - 1
    full = rs._propagators(xyz, k, 3, np.arange(len(xyz) * n), None, leg_factor=factor)
    for i, blocks in enumerate(rs._translation_blocks(vec, k, 3)):
        u = next(full)
        h = rec._upper(
            blocks.reshape(-1, n), factor(k[i], np.linalg.norm(vec, axis=1)), *layout
        )
        direct = (u @ q.toarray())[reps]
        ref = g[:, None] * direct[perm]
        np.testing.assert_allclose(h + np.triu(h, 1).T, ref, rtol=1e-11, atol=1e-12)
        b = np.sqrt(0.5 * np.expm1(2j * d[i, reps // n, np.array(lm)[reps % n, 0]]))
        rhs = b * direct[:, 0]
        out = direct[0] * b
        a = np.eye(len(b)) - b[:, None] * direct * b
        work = int(rec.zsysv_lwork(len(b), lower=1)[0].real)
        single, total, res = rec._solve(h, b, perm, g, work)
        np.testing.assert_allclose(
            [single, total],
            [out @ rhs, out @ np.linalg.solve(a, rhs)],
            atol=1e-12,
            rtol=0,
        )
        assert res < 1e-12
        np.testing.assert_allclose(
            rec._matvec(h, rhs), g * (a @ rhs)[perm], atol=1e-12, rtol=1e-12
        )


def test_series_matches_independent_xyz_polarizations(monkeypatch):
    xyz, k, d = fixture()
    factors = [factor, lambda k, r: np.zeros((len(k), r.size)), factor]
    results = [rs.k_edge_chi(xyz, k, d, leg_factor=f) for f in factors]
    original = rs._translation_blocks
    calls = []

    def spy(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(rs, "_translation_blocks", spy)
    cases = rec.cubic_k_edge_series(xyz + [3, 0, 1], k, d, leg_factors=factors)
    assert calls == [1]
    for case, reference in zip(cases, results, strict=True):
        np.testing.assert_allclose(case.full, reference.full, atol=1e-12, rtol=0)
        np.testing.assert_allclose(case.single, reference.single, atol=1e-12, rtol=0)
    assert not np.shares_memory(cases[0].k, cases[-1].k)
    assert not np.shares_memory(cases[0].single, cases[-1].single)


def test_repeated_temperatures_and_zero_point_motion():
    xyz, k, d = fixture()
    inputs = xyz, k, d, np.array([0.1, 0.14])
    temps = [293.0, 0.0, 293.0, 11.0]
    a = cu.propagate_series(inputs, temps, "direct")
    b = cu.propagate_series(inputs, temps, "reciprocal")
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x.full, y.full, atol=1e-12, rtol=0)
        np.testing.assert_allclose(x.single, y.single, atol=1e-12, rtol=0)
    assert not np.array_equal(b[0].full, b[1].full)
    np.testing.assert_array_equal(b[0].full, b[2].full)


def test_residual_uses_original_metric(monkeypatch):
    # A deliberate error on a large orbit must be divided by its multiplicity.
    h = np.array([[2j, 1j, 0], [0, 1j, 2.0], [0, 0, 1j]], complex)
    g = np.array([1, 8j, 8j])
    order = np.array([0, 2, 1])
    b = np.array([0.4j, 0.2, 0.2])
    y = np.array([1 + 1j, -1j, 0.3])

    def fake(a, c, **kwargs):
        return None, None, y[:, None], 0

    monkeypatch.setattr(rec, "zsysv", fake)
    rhs = b * h[0]
    _, _, res = rec._solve(h, b, order, g, 1)
    a = h + np.triu(h, 1).T
    assert res == pytest.approx(
        np.linalg.norm((a @ y - rhs) / g) / max(1, np.linalg.norm(rhs / g))
    )


@pytest.mark.parametrize("value", [np.nan, 1.1, -0.1, 0.2j])
def test_reject_nonphysical_transmission(value):
    with pytest.raises(ValueError, match="attenuation"):
        rec.cubic_k_edge_series(
            *fixture(), leg_factors=[lambda k, r: np.full((len(k), r.size), value)]
        )


def test_reject_broken_symmetry_and_invalid_scan():
    xyz, k, d = fixture()
    with pytest.raises(ValueError, match="cubic"):
        rec.cubic_k_edge_series(xyz[:-1], k, d[:, :-1], leg_factors=[factor])
    with pytest.raises(ValueError, match="nonempty"):
        rec.cubic_k_edge_series(xyz, k, d, leg_factors=[])
    with pytest.raises(ValueError, match="attenuation"):
        rec.cubic_k_edge_series(xyz, k, d, leg_factors=[lambda k, r: r])
    d[0, 1, 0] += 0.2
    with pytest.raises(ValueError, match="cubic"):
        rec.cubic_k_edge_series(xyz, k, d, leg_factors=[factor])
    isolated = rec.cubic_k_edge_series(xyz[:1], k, d[:, :1], leg_factors=[factor])
    np.testing.assert_array_equal(isolated[0].full, np.zeros(2))
