"""Analytic limits and independent integration for the retarded continuum."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from atomx.embedding.continuum import resolvent_weights as weights
from atomx.embedding.projected_dyson import projected_dyson


def test_real_boundary_nonuniform_and_knots():
    grid = np.array([-2.0, -1.5, 0.0, 3.0])
    z = np.array([-3.0, -1.5, -1.0, 0.0, 1.0, 4.0])
    w = weights(grid, z)
    log = np.log(abs((z + 2) / (z - 3))) - 1j * np.pi * ((z > -2) & (z < 3))
    assert_allclose(w.sum(1), log, atol=2e-14, rtol=0)
    assert_allclose(w @ grid, z * log - 5, atol=2e-14, rtol=0)
    for i, column in enumerate(np.eye(len(grid))):
        local = np.interp(z, grid, column, left=0, right=0)
        assert_allclose(w[:, i].imag, -np.pi * local, atol=2e-14, rtol=0)
    assert_allclose(weights(grid, z + 1e-15j), w, atol=5e-13, rtol=0)


def test_lifetime_against_gauss_and_far_tail():
    x = np.array([-4.0, -2.0, -1.99, 0.0, 2.5])
    z = np.array([-6 + 0.5j, -2 + 0.4j, 1 + 2j, 2.5 + 0.4j, 1e11j, -1e12 + 1j])
    nodes, wt = np.polynomial.legendre.leggauss(96)
    ref = np.zeros((len(z), len(x)), dtype=complex)
    for i, h in enumerate(np.diff(x)):
        t = (nodes + 1) / 2
        a = h / 2 * wt / (z[:, None] - x[i] - h * t)
        ref[:, i] += a @ (1 - t)
        ref[:, i + 1] += a @ t
    w = weights(x, z)
    assert_allclose(w.real, ref.real, rtol=2e-11, atol=1e-34)
    assert_allclose(w.imag, ref.imag, rtol=2e-11, atol=1e-34)
    assert np.all(w.imag < 0)


def test_signed_continuum_into_projected_dyson():
    x = np.array([-1.0, 0.0, 1.0])
    z = np.array([0.0, 0.23, 0.2 + 0.6j])
    density = np.array([[1.0, 0.5j], [-0.5j, 0.5]])
    g = (weights(x, z) @ np.ones(3))[:, None, None] * density
    result = projected_dyson(g, [[-0.41j]], n_sources=1)
    exact = np.linalg.inv(np.linalg.inv(g) + np.diag([0, 0.41j]))
    assert_allclose(result.response[:, 0, 0], exact[:, 0, 0], rtol=2e-14)


@pytest.mark.parametrize(
    "x,z",
    [
        ([0], [1j]),
        ([1, 1], [1j]),
        ([1, 0], [1j]),
        ([0, 1j], [1j]),
        ([0, np.inf], [1j]),
        ([0, 1], [np.nan]),
        ([0, 1], [-1j]),
        ([0, 1], [0.0]),
        ([0, 1], [1.0]),
        ([0, 1], []),
        ([0, 1], 1j),
    ],
)
def test_invalid_band_or_pole(x, z):
    with pytest.raises(ValueError):
        weights(x, z)


def test_change_of_energy_unit():
    grid = np.array([-2.0, -0.5, 0, 3.0])
    query = np.array([0.25 + 0.4j, -0.5, -1 + 0.1j])
    expected = weights(grid, query)
    for scale in (1e-180, 1e180):
        assert_allclose(
            weights(grid * scale, query * scale), expected, rtol=1e-11, atol=1e-12
        )


@pytest.mark.parametrize(
    "x,z",
    [
        ([0, 90], [5e-324j]),
        ([0, 1e308], [5e307j]),
    ],
)
def test_unresolved_machine_limits(x, z):
    with pytest.raises(ValueError):
        weights(x, z)


def test_resolved_phase_even_if_width_over_band_underflows():
    w = weights([0, 1e200], [1e-200j, 1e200 + 1e-200j])
    assert_allclose(w.imag, -np.eye(2) * np.pi / 2, rtol=1e-14, atol=0)
