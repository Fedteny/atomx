"""Finite-window optical moments and the retarded many-pole sum."""

from math import pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from atomx.scattering.electron_gas import on_shell_self_energy
from atomx.scattering.many_pole import loss_poles, many_pole_self_energy


@pytest.mark.parametrize("bins", [1, 5, 32, 64])
def test_two_moments_linear_segments_including_origin(bins):
    x = np.array([0, 0.02, 0.3, 0.300001, 1.5, 4.0])
    y = np.array([0, 0.8, 1.1, 0.1, 0.33, 0.01])
    omega, g = loss_poles(x, y, bins)
    assert len(omega) == bins
    assert np.all(g > 0) and np.all(np.diff(omega) > 0)
    edges = np.geomspace(x[1], x[-1], bins + 1)
    edges[0] = 0
    for i, (left, right) in enumerate(zip(edges, edges[1:], strict=False)):
        assert left < omega[i] < right
        for power, value in [(-1, g[i]), (1, g[i] * omega[i] ** 2)]:
            ref = (
                2
                / pi
                * quad(
                    lambda w, power=power: w**power * np.interp(w, x, y),
                    left,
                    right,
                    points=x,
                    epsabs=1e-13,
                )[0]
            )
            assert value == pytest.approx(ref, rel=1e-11, abs=1e-14)


def test_finite_window_and_empty_bin():
    # Constant on [1, 4] gives inverse moment log(4), with no low-energy tail.
    omega, g = loss_poles([1, 4], [0.5, 0.5], bins=1)
    assert g[0] == pytest.approx(np.log(4) / pi)
    assert omega[0] ** 2 == pytest.approx(7.5 / np.log(4))
    omega, g = loss_poles([1, 2, 4, 8], [0, 0, 2, 3], bins=3)
    assert len(omega) == 2 and omega.min() > 2 and np.all(g > 0)


def test_single_pole_reduces_to_electron_gas():
    kf = 0.8
    p = np.array([0.8, 1.05, 1.8, 4.0])
    w = sqrt(4 * kf**3 / (3 * pi))
    result = many_pole_self_energy(p, kf, [w], [1.0])
    np.testing.assert_allclose(result, on_shell_self_energy(p, kf), atol=1e-13, rtol=0)
    assert result[0].imag == 0 and np.all(result.imag <= 0)


def test_exchange_once_even_for_incomplete_static_sum():
    kf = 1.0
    p = np.array([1.0, 1.2, 2.2])
    fock = np.array(
        [
            -1 / pi,
            *[
                ((v**2 - 1) / (2 * v) * np.log((v + 1) / (v - 1)) - 1) / pi
                for v in p[1:]
            ],
        ]
    )
    a = many_pole_self_energy(p, kf, [0.15], [1])
    b = many_pole_self_energy(p, kf, [2.0], [1])
    target = fock + 0.1 * (a - fock) + 0.45 * (b - fock)
    result = many_pole_self_energy(p, kf, [0.15, 2], [0.1, 0.45])
    np.testing.assert_allclose(result, target, atol=1e-14, rtol=0)
    assert result[1].imag < 0 and b[1].imag == 0
    np.testing.assert_allclose(
        many_pole_self_energy(p, kf, [1.0], [0]), fock, atol=1e-14, rtol=0
    )


@pytest.mark.parametrize(
    "x, loss, bins",
    [
        ([0, 1], [0.1, 1], 1),
        ([1, 1], [1, 1], 2),
        ([0, 1], [0, -1], 2),
        ([0, 1], [0, np.nan], 1),
        ([-1, 0], [1, 2], 3),
        ([1, 2], [0, 0], 2),
        ([1, 2], [1, 2], 0),
        ([1, 2], [1, 2], 2.1),
    ],
)
def test_invalid_spectra(x, loss, bins):
    with pytest.raises(ValueError):
        loss_poles(x, loss, bins)


@pytest.mark.parametrize(
    "omega, weights", [([0], [1]), ([2], [-1]), ([1j], [1]), ([1, 2], [1])]
)
def test_invalid_poles(omega, weights):
    with pytest.raises(ValueError):
        many_pole_self_energy(1.0, 1.0, omega, weights)
