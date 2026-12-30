"""Angular and compound-Poisson tests independent of the Cu input files."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import poisson

from atomx.constants import CODATA, DEFAULT_CODATA_VERSION
from atomx.embedding.elnes_transport import annular_sticks, plural_scattering


def momentum(energy_eV):
    # SI p*c = sqrt(T(T+2mc²)), fixed to the project's CODATA release.
    si = CODATA[DEFAULT_CODATA_VERSION]
    rest = si["_me"] * si["_c"] ** 2
    t = energy_eV * si["_e"]
    pc = np.sqrt(t * (t + 2 * rest))
    return pc * si["_a0"] * 2 * np.pi / (si["_c"] * si["_hplanck"])


def test_dipole_and_aperture_additivity():
    q = np.array([0.001, 0.25, 1.0, 4.0])
    loss = np.array([530, 932, 1000])
    s = q[:, None] ** 2 * np.array([1.0, 2.0, 3.0])
    ki, kf = momentum(200_000), momentum(200_000 - loss)
    reference = (
        np.pi
        / ki**2
        * np.array([1.0, 2.0, 3.0])
        * np.log1p(4 * ki * kf * np.sin(0.01) ** 2 / (ki - kf) ** 2)
    )

    def disk(lo, hi):
        return annular_sticks(loss, q, s, beam_eV=200_000, inner_mrad=lo, outer_mrad=hi)

    np.testing.assert_allclose(disk(0, 20), reference, rtol=1e-10, atol=0)
    np.testing.assert_allclose(
        disk(0, 20), disk(0, 5) + disk(5, 20), rtol=1e-13, atol=0
    )


def test_independent_angle_quadrature():
    ki, kf = momentum(200_000), momentum(200_000 - 930)
    q = np.array([0.01, 0.5, 1.0, 5.0])
    s = np.array([0.1, 0.8, 0.2, 0.9]) * q**2

    def integrand(theta):
        x = (ki - kf) ** 2 + 4 * ki * kf * np.sin(theta / 2) ** 2
        y = np.interp(x, q**2, s / q**2)
        return 2 * np.pi * np.sin(theta) * (kf / ki) * y / x

    knots = 2 * np.arcsin(np.sqrt((q[1:3] ** 2 - (ki - kf) ** 2) / (4 * ki * kf)))
    expected = quad(integrand, 0.001, 0.02, points=knots, epsabs=1e-15)[0]
    actual = annular_sticks(
        [930], q, s[:, None], beam_eV=200_000, inner_mrad=1, outer_mrad=20
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("q", [[0, 1, 4], [0.01, 0.1], [1, 2, 4], [0.01, 4, 4]])
def test_reject_dipole_row_uncovered_or_repeated_momenta(q):
    with pytest.raises(ValueError):
        annular_sticks(
            [930], q, np.ones((len(q), 1)), beam_eV=200_000, inner_mrad=0, outer_mrad=20
        )


def test_zero_thickness_and_one_extra_loss_mode():
    x = np.zeros(14)
    x[1] = 3
    np.testing.assert_array_equal(plural_scattering(x, [0, 0, 1], 0).spectrum, x)
    result = plural_scattering(x, [0, 0, 1], 2.5)
    prob = poisson.pmf(np.arange(7), 2.5)
    np.testing.assert_allclose(result.spectrum[1::2], 3 * prob, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(result.spectrum[::2], 0.0)
    assert result.overflow == pytest.approx(3 * poisson.sf(6, 2.5), abs=1e-14)


def test_two_modes_all_orders_and_overflow_do_not_wrap():
    x = np.array([0, 1.1, 0.2, 0, 3, 0, 0, 9])
    p = [0, 0.2, 0, 0.8]
    term = x
    expected = np.zeros_like(x)
    for order in range(len(x)):
        expected += poisson.pmf(order, 0.7) * term
        term = np.convolve(term, p)[: len(x)]
    result = plural_scattering(x, p, 0.7)
    np.testing.assert_allclose(result.spectrum, expected, rtol=0, atol=1e-14)
    assert result.spectrum[0] == 0
    assert result.overflow == pytest.approx(x.sum() - expected.sum(), abs=1e-14)


@pytest.mark.parametrize(
    "p,mu", [([0, 1.1], 1), ([1, 0], 1), ([0, 1], -1), ([0, 1], np.nan)]
)
def test_no_silent_renormalization_or_invalid_mean(p, mu):
    with pytest.raises(ValueError):
        plural_scattering([0, 2], p, mu)


def test_phase2_edge_order_anchor_and_dipole_control(tmp_path):
    import json

    from scripts.excited_cu_transport import run

    q = np.array([0, 0.001, 1, 4])
    delta = np.zeros((2, 29, 29))
    delta[1, 0, 0] = 3.0
    weights = np.zeros((2, len(q), 29, 29))
    weights[1, :, 0, 0] = [1, 1e-6, 1, 16]
    path = tmp_path / "cu.npz"
    np.savez(path, cu_q=q, cu_weights=weights, cu_delta=delta, cu_split=20.0)
    data = run(path, beam_eV=200_000, inner_mrad=0, outer_mrad=20, mean_losses=0.5)
    loss, signal = data["loss_eV"], data["single"]
    np.testing.assert_allclose(signal, data["dipole"], rtol=1e-13, atol=0)
    assert loss @ signal / signal.sum() == pytest.approx(932.7 + 3 + 20, abs=1e-10)
    meta = json.loads(data["metadata"])
    assert meta["centroid_shift_eV"] == pytest.approx(10.0, abs=1e-9)
    assert meta["overflow_fraction"] < 1e-10
