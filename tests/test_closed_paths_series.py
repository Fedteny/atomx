"""Signed multi-temperature path sums against ungrouped, sequential returns."""

from itertools import product

import numpy as np
import pytest

from atomx.scattering.closed_paths import closed_paths, closed_paths_temperatures
from atomx.scattering.debye import correlated_debye_path_msrd
from atomx.scattering.real_space import _propagators


def inputs():
    xyz = np.array([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [0.0, 1.9, 0.0]])
    k = np.array([2.31, 4.13])
    phases = np.random.default_rng(241).uniform(-0.37, 0.52, (len(k), 3, 3))
    return xyz, k, phases, np.array([0.06, 0.21])


def test_all_orders_against_unfactored_heterogeneous_paths():
    xyz, p, d, loss = inputs()
    temperatures = [0, 293, 85, 0]
    many = closed_paths_temperatures(
        xyz, p, d, loss, temperatures_K=temperatures, half_length_A=9, max_legs=6
    )
    # Explicit paths preserve order, direction, internal returns to site zero
    # and phase types even where the two neighbors are geometrically equivalent.
    expected = np.zeros((5, len(p)))
    blocks = list(_propagators(xyz, p, 2, np.arange(27), None))
    t = 0.5 * np.expm1(2j * np.repeat(d, [1, 3, 5], axis=-1))
    for legs in range(2, 7):
        for interior in product(range(len(xyz)), repeat=legs - 1):
            path = (0, *interior, 0)
            if np.any(np.diff(path) == 0):
                continue
            length = np.linalg.norm(np.diff(xyz[list(path)], axis=0), axis=1).sum()
            var = correlated_debye_path_msrd(xyz[list(path[:-1])], temperature_K=85)
            for j, u in enumerate(blocks):
                wave = np.eye(9, dtype=complex)[:, 1:4]
                for step, (a, b) in enumerate(zip(path[:-1], path[1:], strict=True), 1):
                    wave = u[9 * b : 9 * b + 9, 9 * a : 9 * a + 9] @ wave
                    if step < legs:
                        wave = t[j, b, :, None] * wave
                z = np.exp(2j * d[j, 0, 1]) * np.trace(wave[1:4]) / 3
                expected[legs - 2, j] += z.real * np.exp(
                    -loss[j] * length - 2 * p[j] ** 2 * var
                )
    np.testing.assert_allclose(many[2]["exact"], expected, atol=1e-13, rtol=0)
    for item, temp in zip(many, temperatures, strict=True):
        short = closed_paths(xyz, p, d, loss, half_length_A=9, temperature_K=temp)
        for key in short:
            np.testing.assert_array_equal(item[key][:3], short[key])
    for key in many[0]:
        np.testing.assert_array_equal(many[0][key], many[-1][key])
        assert not np.shares_memory(many[0][key], many[-1][key])
    assert np.max(abs(many[0]["exact"] - many[1]["exact"])) > 1e-6


@pytest.mark.parametrize(
    "temps", [[], 0, [1j], [[1]], [-1], [0, np.nan], [np.inf], ["293"]]
)
def test_invalid_temperature_series(temps):
    with pytest.raises(ValueError):
        closed_paths_temperatures(*inputs(), temperatures_K=temps)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint8, np.uint16, np.uint64])
def test_leg_count_accepts_numpy_integers(dtype):
    expected = closed_paths(*inputs(), max_legs=4)
    actual = closed_paths(*inputs(), max_legs=dtype(4))
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_temperature_series_budget_and_empty_cutoff():
    with pytest.raises(ValueError, match="path results"):
        closed_paths_temperatures(*inputs(), temperatures_K=np.zeros(1_000_000))
    for result in closed_paths_temperatures(
        *inputs(), temperatures_K=[0.0, 400.0], half_length_A=0.1
    ):
        for value in result.values():
            np.testing.assert_array_equal(value, 0)


def test_batch_boundary_preserves_complete_resolvent_orders():
    """More than two 8192-class batches, including the final partial batch."""
    from atomx.scattering.debye import correlated_debye_msrd

    xyz = 2.0 * np.array(list(product([0, 1], repeat=3)))
    p = np.array([3.1])
    d = np.random.default_rng(13).uniform(-0.42, 0.42, (1, 8, 2))
    q = closed_paths(xyz, p, d, 0.0, temperature_K=100, half_length_A=11, max_legs=6)
    assert q["classes"].sum() > 2 * 8192
    # Each site has its own phase type. Classes cannot combine distinct walks.
    np.testing.assert_array_equal(q["classes"], q["count"])

    def factor(k, r):
        return np.exp(-k * k * correlated_debye_msrd(r, temperature_K=100))

    u = next(_propagators(xyz, p, 1, np.arange(32), None, leg_factor=factor))
    t = np.expm1(2j * np.repeat(d[0], [1, 3], axis=1).ravel()) / 2
    step = u * t
    expected = []
    for n in range(2, 7):
        z = np.linalg.matrix_power(step, n - 1) @ u
        expected.append((np.exp(2j * d[0, 0, 1]) * np.trace(z[1:4, 1:4])).real / 3)
    np.testing.assert_allclose(q["leg"][:, 0], expected, atol=1e-13, rtol=0)
