"""Independent checks for the frozen Cu single-site background."""

import json

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn

from scripts import cu_k_background as bg


def test_dirac_1s_and_free_p_dipoles():
    z = 8.0
    energy, _, bound = bg.initial(lambda x: -z / x, 2000)
    r, weights, p, q = bound
    exact = bg.constants.C_SQ * (np.sqrt(1 - z**2 / bg.constants.C_SQ) - 1)
    assert abs(energy / exact - 1) < 1e-6

    # Independent nonrelativistic 1s test function. The free Dirac
    # upper component is ±A p r j1(pr) with A fixed by δ(E−E').
    large = 2 * z**1.5 * r * np.exp(-z * r)
    momenta = np.array([0.85, 2.0, 4.75])
    amp, phase = bg.dipoles(
        (r, weights, large, np.zeros_like(r)), np.zeros_like, momenta, 2000
    )
    normalization = np.sqrt(
        (1 + np.sqrt(1 + momenta**2 / bg.constants.C_SQ)) / (np.pi * momenta)
    )
    expected = 16 * z**2.5 * normalization * momenta**2 / (z * z + momenta**2) ** 3
    np.testing.assert_allclose(
        abs(amp), np.column_stack([expected] * 2), atol=0, rtol=1e-6
    )
    np.testing.assert_allclose(np.sin(phase), 0, atol=1e-9)
    np.testing.assert_allclose(
        bg.background(np.array([1.0, 2.0]), np.eye(2)), [4 / 3, 4 / 3], rtol=1e-12
    )
    # Check the opposite signs of the free p3/2 and p1/2 lower components
    # against an independent Bessel representation and different quadrature.
    both, delta = bg.dipoles(bound, np.zeros_like, momenta, 2000)
    for i, k in enumerate(momenta):
        x = k * r
        a = normalization[i] * x
        ratio = k / (
            bg.constants.SPEED_OF_LIGHT * (1 + np.sqrt(1 + k * k / bg.constants.C_SQ))
        )
        for j, (l, sign) in enumerate(((2, -1), (0, 1))):
            expected = simpson(
                r
                * a
                * (p * spherical_jn(1, x) + sign * q * ratio * spherical_jn(l, x)),
                x=r,
            )
            np.testing.assert_allclose(
                both[i, j], expected * np.cos(delta[i, j]), rtol=1e-7, atol=0
            )


def test_weighted_loss_ratio():
    k = np.arange(5, dtype=float)
    # Loss of 3 in k² units maps k=2 to k=1, inaccessible at k=0,1.
    matrix, _ = bg.sat.sat.conditional_map(
        k, k[:3], np.array([0.25, 0, 0, 0.75, 0]), step_eV=bg.sat.sat.EV_A2
    )
    mu = np.arange(1.0, 6.0)
    chi = np.array([-2.0, 1.0, -1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        bg.weighted(chi, mu, matrix), [-2, 1, 1 / 3], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        bg.weighted(chi, np.ones_like(mu), matrix), matrix @ chi, atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        bg.weighted(np.ones_like(chi), mu, matrix), 1, atol=1e-10, rtol=0
    )
    with pytest.raises(ValueError):
        bg.weighted(chi, -mu, matrix)
    with pytest.raises(ArithmeticError):
        bg.weighted(chi, mu, -matrix)


def test_frozen_background_and_direct_loss_replay(tmp_path):
    report = json.loads((bg.HERE / "report.json").read_text())
    control = json.loads(bg.CONTROL.read_text())
    assert bg.sat.sha(bg.CONTROL) == bg.CONTROL_SHA
    assert len(report["scores"]) == 15
    mu, files = bg.archive(None, tmp_path)
    assert files.items() <= report["sources"].items()
    models, errors = bg.curves(mu, control)
    assert report["numerical_pass"]
    for key, values in errors.items():
        assert values == pytest.approx(report["numerical_errors"][key], abs=1e-10)
        assert max(values.values()) < (1e-4 if key == "step002" else 0.005)

    # Independent pointwise spline evaluation, using no conditional map.
    kernel = bg.sat.kernel()
    losses = np.arange(len(kernel.probability)) * kernel.step_eV
    c = bg.sat.sat.EV_A2
    coarse = mu[::2, 0]
    raw = np.vstack(
        [bg.sat.spectra()[0], bg.feff_control.spectra(control["feff_input"])[0]]
    )
    interpolate = CubicSpline(bg.K[::2], np.vstack([coarse, coarse * raw]), axis=-1)
    trial = np.vstack([models["candidate"], models["feff_dipole"]])
    for j in (0, 20, 40, 60):
        e = c * bg.sat.K[j] ** 2
        ok = losses <= e
        v = interpolate(np.sqrt((e - losses[ok]) / c)) @ kernel.probability[ok]
        np.testing.assert_allclose(trial[:, j], v[1:] / v[0], atol=1e-10, rtol=0)

    tr = bg.val.transfer
    e, y, _, _ = tr.transmission(tr.checked(tr.XDI, tr.XDI_SHA))
    for name, edge in tr.EDGES.items():
        target, _ = tr.independent(e, y, edge)
        for model, z in models.items():
            scores = report["scores"]["aps92_" + name][model]
            assert bg.val.score(z[-1], target) == pytest.approx(scores, abs=1e-9)
    with pytest.raises(ValueError, match="fields"):
        bg.radial(bg.CONTROL)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Single-site Cu E1 background worsens 293 K full R, 0.082404→0.082937",
)
def test_full_window_room_temperature_improvement():
    row = json.loads((bg.HERE / "report.json").read_text())["scores"]["293"]
    assert row["candidate"]["R"] <= row["atomx_flat"]["R"]
