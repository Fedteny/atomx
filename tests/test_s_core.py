"""A signed, independent Clebsch-Gordan expansion for electric s-core sources."""

import numpy as np
import pytest

from atomx.angular.clebsch import clebsch_gordan
from atomx.embedding.s_core import electric_s_core


@pytest.mark.parametrize("ell", [1, 2])
def test_complex_sources_against_clebsch_gordan(ell):
    n = 2 * ell + 1
    rng = np.random.default_rng(271 * ell)
    x, y = rng.normal(size=(2, 7, n)) + 1j * rng.normal(size=(2, 7, n))
    actual = electric_s_core(x, y)
    expected = np.zeros((7, n, 2, 2), complex)
    for q in range(-ell, ell + 1):
        for i, core in enumerate((1, -1)):
            mj = 2 * q + core
            for j, electron in enumerate((1, -1)):
                m = (mj - electron) // 2
                if abs(m) > ell:
                    continue
                for tj, data in ((n - 2, x), (n, y)):
                    if abs(mj) <= tj:
                        a = clebsch_gordan(2 * ell, 2 * q, 1, core, tj, mj)
                        b = clebsch_gordan(2 * ell, 2 * m, 1, electron, tj, mj)
                        expected[:, q + ell, i, j] += a * b * data[:, m + ell]
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        (abs(actual) ** 2).sum(axis=(1, 2, 3)),
        2 * (ell * abs(x) ** 2 + (ell + 1) * abs(y) ** 2).sum(axis=1) / n,
    )


def test_spin_independent_propagation_commutes_with_recoupling():
    x = np.array([[0, 1, 0], [1j, 0, 2]])
    y = np.array([[1j, -1, 2], [0, 2, 1]])
    g = np.array([[0.2 - 1j, 0.4j], [-0.4j, 0.3 - 2j]])
    full = electric_s_core(x, y)
    np.testing.assert_allclose(
        electric_s_core(g @ x, g @ y), np.einsum("ab,bqst->aqst", g, full), atol=1e-14
    )
    np.testing.assert_allclose(electric_s_core(x, x), x[..., None, None] * np.eye(2))
    np.testing.assert_allclose(full[0, 0, 0, 1], -2 * np.sqrt(2) / 3)
    np.testing.assert_allclose(full[:, -1, 0, 0], y[:, -1])


@pytest.mark.parametrize(
    "bad", [np.ones(2), np.ones(7), [1, 2, np.inf], True, [], ["a"] * 3]
)
def test_invalid_channels(bad):
    with pytest.raises(ValueError):
        electric_s_core(bad, bad)


def test_reject_implicit_broadcast():
    with pytest.raises(ValueError):
        electric_s_core(np.ones((2, 3)), np.ones(3))
