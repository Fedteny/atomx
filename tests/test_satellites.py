"""Independent positivity, moment and signed shift tests for the loss operator."""

import numpy as np
import pytest
from scipy.integrate import quad

from atomx.constants import HARTREE_EV
from atomx.embedding.elnes_transport import plural_scattering
from atomx.scattering import satellites as sat


def test_compound_matches_independent_linear_recurrence():
    prob = np.zeros(128)
    prob[[1, 3, 26, 120]] = [0.05, 0.6, 0.15, 0.2]
    for rate in (0.0, 0.3, 4.0, 25.0):
        actual, _, tail = sat.compound_prefix(rate * prob, rate)
        ref = plural_scattering(np.eye(1, 128)[0], prob, rate)
        np.testing.assert_allclose(actual, ref.kernel, atol=2e-14, rtol=0)
        assert abs(1 - actual.sum() - ref.overflow) < 3e-14
        assert tail <= 1e-14
    actual, order, tail = sat.compound_prefix([0, 0, 0.8], 1.2)
    np.testing.assert_allclose(actual, np.exp(-1.2) * np.array([1, 0, 0.8]))
    assert order == 1 and tail == 0
    assert sat.compound_prefix([0.0], 0.5)[2] == 0


def test_single_pole_against_direct_momentum_integrals():
    kf, omega, strength = 1.17, 0.4, 0.52
    step = 0.03
    p = sat.point_hole_loss(kf, [omega], [strength], step_eV=step, stop_eV=70.0)

    def energy(q):
        return np.sqrt(omega**2 + kf**2 * q * q / 3 + q**4 / 4)

    def rate(q):
        return strength * omega**2 / (np.pi * energy(q) ** 3)

    total = quad(rate, 0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
    first = quad(lambda q: energy(q) * rate(q), 0, np.inf, epsabs=1e-13, epsrel=1e-13)[
        0
    ]
    assert p.mean_eV == pytest.approx(first * HARTREE_EV, abs=1e-11)
    assert p.probability[0] == pytest.approx(np.exp(-total), abs=1e-12)
    from scipy.optimize import brentq

    for n in (420, 2180):
        limit = brentq(lambda q, n=n: energy(q) * HARTREE_EV - (n + 0.5) * step, 0, 10)
        assert p.intensity[: n + 1].sum() == pytest.approx(
            quad(rate, 0, limit)[0], abs=1e-12
        )
    assert not p.probability.flags.writeable
    assert 0 < p.overflow < 1
    assert p.probability.sum() + p.overflow == pytest.approx(1)
    assert p.orders > 1 and p.order_tail < 1e-13


def test_signed_cubic_at_threshold_and_discrete_loss():
    k = np.array([0, 0.2, 0.49, 1.21, 1.38, 2.0])

    def f(x):
        return x**3 - 3.2 * x + 1

    prob = np.array([0.4, 0.5, 0, 0, 0])
    m, available = sat.conditional_map(k, k, prob, step_eV=sat.EV_A2)
    shifted = np.sqrt(np.maximum(k * k - 1, 0))
    expected = np.where(k >= 1, (0.4 * f(k) + 0.5 * f(shifted)) / 0.9, f(k))
    np.testing.assert_allclose(m @ f(k), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(m.sum(1), 1, atol=1e-13)
    np.testing.assert_allclose(available, np.where(k >= 1, 0.9, 0.4))
    ident, _ = sat.conditional_map(k, k, [1, 0, 0, 0, 0], step_eV=sat.EV_A2)
    np.testing.assert_allclose(ident, np.eye(len(k)), atol=1e-13)


@pytest.mark.parametrize(
    "rate,counts",
    [
        (0.1, [0, 0.3]),
        (-0.1, [0]),
        (np.nan, [0]),
        (33.0, [0]),
        (1.0, [1]),
        (1.0, [0, -0.2]),
        (1.0, [0, 1j]),
    ],
)
def test_invalid_rates(rate, counts):
    with pytest.raises(ValueError):
        sat.compound_prefix(counts, rate)


@pytest.mark.parametrize(
    "kf,w,g,step",
    [
        (0, [1], [1], 1),
        (1, [1, 1], [1], 1),
        (1, [0], [1], 1),
        (1, [1], [-1], 1),
        (1, [1], [1], np.inf),
        (1, [1], [1], 1e-4),
    ],
)
def test_invalid_poles(kf, w, g, step):
    with pytest.raises(ValueError):
        sat.point_hole_loss(kf, w, g, step_eV=step, stop_eV=25)


@pytest.mark.parametrize(
    "k,x,p",
    [
        ([0, 1, 2], [1], [1]),
        ([0, 1, 1, 2], [0], [1]),
        ([1, 2, 3, 4], [2], [1]),
        ([0, 1, 2, 3], [4], [1]),
        ([0, 1, 2, 3], [3], [1]),
        ([0, 1, 2, 3], [0], [0, 1]),
        ([0, 1, 2, 3], [0], [0.9, 0.2]),
    ],
)
def test_invalid_map(k, x, p):
    with pytest.raises(ValueError):
        sat.conditional_map(k, x, p, step_eV=1)
