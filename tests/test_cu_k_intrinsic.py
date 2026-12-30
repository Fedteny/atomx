"""Independent oscillator, angular and radial checks of the Cu loss probe."""

import numpy as np
import pytest
from scipy.special import beta, roots_legendre

from scripts import cu_k_intrinsic as cu


def test_intrinsic_moment_and_poisson_sum():
    # With a vanishing q² coefficient the remaining quartic integral is a beta integral.
    omega = np.array([0.2, 1.3])
    g = np.array([0.7, 0.13])
    moments = cu.moments(0.0, omega, g)
    expected = (g * np.sqrt(2 / omega) * beta(0.25, 1.25) / (4 * np.pi)).sum()
    assert moments["a"] == pytest.approx(expected, abs=1e-12)
    assert moments["first_Ha"] == pytest.approx(
        (g * np.sqrt(omega) / 2).sum(), abs=1e-12
    )
    n = np.arange(0, 32)
    probabilities = moments["elastic"] * np.r_[1.0, np.cumprod(expected / n[1:])]
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-13)
    # Single loss energy one in dimensionless time.
    t = 0.79
    np.testing.assert_allclose(
        probabilities @ np.exp(-1j * t * n),
        np.exp(expected * cu.mode(1, t / 2)[0]),
        atol=1e-13,
        rtol=0,
    )


@pytest.mark.parametrize(
    "a,b",
    [
        (0.0, 0.0),
        (0.0, 1.7),
        (1.0, 0.0),
        (1.0, 1.0),
        (1.9, 1.1),
        (3.0, 4.1),
        (9.0, 12.0),
    ],
)
def test_direct_time_ordering_and_real_norm_identity(a, b):
    # Integrate both time-ordered domains without using the Si/Cin primitives.
    # Unit interval per leg, path r=0->1->0. Split at the reversal cusp.
    y, w = roots_legendre(48)
    t = (y + 1) / 2
    times, weights = np.r_[t, 1 + t], np.r_[w, w] / 2
    r = 1 - abs(times - 1)
    angular = np.exp(1j * a * y[:, None] * r)
    zero = weights @ np.exp(-1j * b * times)
    projectile = angular @ (weights * np.exp(-1j * b * times))
    pair = -0.5 * b * b * ((w / 2) @ abs(zero - projectile) ** 2)
    electron = -0.5 * b * b * ((w / 2) @ abs(projectile) ** 2)
    # Integrate s from 0 to the first cusp or the observation time, then from 1 to t.
    cross = 0j
    for u, weight in zip(times, weights, strict=True):
        for left, right in [(0, min(1, u)), (1, u)]:
            if right <= left:
                continue
            s = left + (right - left) * t
            angular_sum = np.sinc(a * (1 - abs(u - 1)) / np.pi) + np.sinc(
                a * (1 - abs(s - 1)) / np.pi
            )
            cross += (
                weight
                * b
                * b
                * (right - left)
                * (w / 2 @ (angular_sum * np.exp(-1j * b * (u - s))))
            )
    cross += 2j * b * (weights @ np.sinc(a * r / np.pi))
    h, x, e = cu.mode(a, b)
    np.testing.assert_allclose(
        [x, e, h.real + x.real + e], [cross, electron, pair], atol=1e-10, rtol=0
    )
    assert pair <= 0
    assert cu.residual(h, x, charge=0) == 0
    if a == 0:
        np.testing.assert_allclose(2 * h + x, 0, atol=1e-12, rtol=0)
    if b == 0:
        np.testing.assert_allclose([h, x, e], 0, atol=1e-12, rtol=0)


def test_zero_strength_and_angular_tail():
    z = cu.cumulants(
        [1.2], [2.0, 3.0], (0.8, np.array([0.24]), np.array([0.0])), cutoff=4, order=12
    )
    np.testing.assert_array_equal(z, 0)
    h, x, e = cu.mode(np.array([0.1, 2.5, 40.0, 1000.0]), 1.5)
    assert abs(x[-1]) < 0.01 and abs(e[-1]) < 0.01
    assert np.max(h.real + x.real + e) <= 1e-13


def test_spectrum_snapshot_identity():
    for bins in [32, 64]:
        kf, omega, g = cu.poles(bins)
        assert kf > 0 and np.all(g > 0) and np.all(np.diff(omega) > 0)
        assert len(g) == len(omega) == bins
    if cu.bend.ARCHIVE.exists():
        assert cu.export_poles(cu.bend.ARCHIVE) == cu.POLES.read_bytes()


def test_signed_shell_increment_replays_archived_predictions():
    data = np.loadtxt(cu.DOC / "exponents.csv", skiprows=1, delimiter=",")
    radii, k, hr, hi, xr, xi, e, gw = np.moveaxis(data.reshape(9, 61, 8), 2, 0)
    electronic, _ = cu.predict.inputs(cu.predict.COMPACT)
    r, paths, err = cu.single_returns(electronic, cu.series.T)
    assert err < 1e-9
    np.testing.assert_array_equal(radii, np.broadcast_to(r[:, None], radii.shape))
    np.testing.assert_array_equal(k, np.broadcast_to(cu.K, k.shape))
    h, x = hr + 1j * hi, xr + 1j * xi
    assert np.max(hr + xr + e) <= 1e-9
    assert np.max(hr + xr + gw) <= 1e-9
    # Replay one complex entry from the pole integrals without the long scan.
    point = cu.cumulants(r[:1], electronic[1][:1], cu.poles(32), cutoff=32, order=24)
    np.testing.assert_allclose(
        point[:, 0, 0], [h[0, 0], x[0, 0], e[0, 0]], atol=1e-12, rtol=0
    )
    chi = np.loadtxt(cu.DOC / "predictions.csv", skiprows=1, delimiter=",")
    temp, k, base, hole, pair = np.moveaxis(chi.reshape(10, 61, 5), 2, 0)
    np.testing.assert_array_equal(temp[:, 0], cu.series.T)
    np.testing.assert_array_equal(k, np.broadcast_to(cu.K, k.shape))
    np.testing.assert_array_equal(base, cu.bend.baseline()[0])
    for expected, exponent in [(hole, h), (pair, h + x)]:
        difference = np.real(paths * (np.exp(exponent) - 1)).sum(axis=1)
        np.testing.assert_allclose(expected - base, difference, atol=1e-12, rtol=0)
