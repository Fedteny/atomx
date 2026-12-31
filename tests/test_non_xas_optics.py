"""Analytic and experimental checks for the paired dielectric poles."""

import json

import numpy as np
import pytest

from atomx.embedding.band_optics import causal_dielectric, ip_epsilon2
from docs.non_xas import mesh, optics


def test_two_poles_and_spin():
    w = np.linspace(-0.5, 0.5, 101)
    d, eta, v = 0.2, 0.02, 45.0
    args = (
        np.array([[0.0, d]]),
        np.array([[2.0, 0.0]]),
        [1.0],
        [np.array([[[0.5j, 0.0, 0.0]]])],
        np.array([1.0, 0.0, 0.0]),
    )
    s = 2 * 0.5**2 / d**2
    eps = causal_dielectric([d], [s], w, eta, v)
    reference = ip_epsilon2(*args, w, eta, v) - ip_epsilon2(*args, -w, eta, v)
    np.testing.assert_allclose(eps.imag, reference, rtol=2e-14, atol=1e-13)
    np.testing.assert_allclose(eps, eps[::-1].conj(), atol=1e-12)
    assert eps[50] == pytest.approx(1 + 8 * np.pi * d * s / (v * (d**2 + eta**2)))
    assert eps[50].imag == 0
    assert np.all(eps.imag[51:] > 0)
    np.testing.assert_array_equal(
        causal_dielectric([d], [0], w, eta, v), np.ones_like(w)
    )


def test_degenerate_trace_rotation():
    rng = np.random.default_rng(65)
    vel = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    r, _ = np.linalg.qr(rng.normal(size=(3, 3)))

    def eps(v):
        return causal_dielectric(
            [0.5] * 3, (abs(v) ** 2).mean(axis=1), [0.05, 0.5], 0.01, 23.0
        )

    np.testing.assert_allclose(eps(vel), eps(q @ vel @ r), rtol=1e-13)


@pytest.mark.parametrize(
    "i,bad",
    [
        (0, []),
        (0, [0.0]),
        (0, [1 + 2j]),
        (1, [-1]),
        (1, [1, 2]),
        (1, [np.nan]),
        (2, [[1]]),
        (2, [np.inf]),
        (3, 0),
        (4, -1),
    ],
)
def test_bad_inputs(i, bad):
    args = [[1.0], [1.0], [0.0], 0.02, 1.0]
    args[i] = bad
    with pytest.raises(ValueError):
        causal_dielectric(*args)


def test_full_46_measurements():
    result = optics.report()
    assert result["samples"] == 46
    assert result["beats_positive_x"]
    frozen = json.loads((optics.HERE / "optics.json").read_text())
    assert result["input_sha256"] == frozen["input_sha256"]
    extended = mesh.report()
    assert extended["runs"]["12"]["transitions"] == 8064
    for part in ["real", "imag"]:
        np.testing.assert_allclose(
            extended["runs"]["4"]["atomx"][part]["R"],
            result["runs"]["100"]["causal_trace"][part]["R"],
            rtol=1e-12,
        )
        assert (
            extended["runs"]["12"]["atomx"][part]["R"]
            < extended["runs"]["8"]["atomx"][part]["R"]
        )


@pytest.mark.xfail(
    strict=True,
    reason="Si mesh stability and agreement with experiment on both components remain open",
)
def test_si_fine_grids():
    r = mesh.report()
    assert r["beats_exciting"] and all(r["stable"].values())
