"""Frozen NiO lifetime, dispersion, static path window and scoring checks."""

import json

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from atomx.scattering import real_space
from scripts import tier2_nio_loss as ni

HERE = ni.BASE.parent / "loss"


def test_interstitial_charge_energy_zero_and_fwhm():
    _, info = ni.inputs()
    assert info["charge_e"] == pytest.approx(
        36 - 26.248026011805496 - 6.614352749015251
    )
    kf = info["kf_au"]
    fraction = 1 - 4 * np.pi / 3 * (2**3 + 1.45**3) * 4 * (ni.ax.BOHR / 4.17) ** 3
    assert kf**3 / (3 * np.pi**2) == pytest.approx(
        info["charge_e"] * 4 * (ni.ax.BOHR / 4.17) ** 3 / fraction
    )
    grid = np.array([0.0, 3.3, 6.15, 9.0])
    p0, p, delta, rates = ni.propagation(grid, info)
    assert delta[0] == 0
    assert p[0] == p0[0]
    np.testing.assert_allclose((p**2 - p0**2) / 2, -delta.real, rtol=0, atol=1e-14)
    assert np.all(delta[1:].imag < 0)
    # One round trip of length 2R in the lifetime-only group must contain
    # exactly one intensity FWHM in the exponent, even though each leg uses HWHM.
    r = 2.085
    leg = ni.factor(rates["lifetime"])(p0[:, None] / ni.ax.BOHR, np.array([[r]]))
    np.testing.assert_allclose(
        leg[:, 0] ** 2, np.exp(-r * 1.576 / (HARTREE_EV * p0 * ni.ax.BOHR))
    )
    np.testing.assert_allclose(rates["loss"] * p0, rates["dynamic"] * p)
    np.testing.assert_allclose(
        rates["dynamic"] * p * ni.ax.BOHR, 1.576 / (2 * HARTREE_EV) - delta.imag
    )
    shift = dict(info, ef_Ha=info["ef_Ha"] + 1, zero_Ha=info["zero_Ha"] + 1)
    q0, q, s, _ = ni.propagation(grid, shift)
    np.testing.assert_allclose(p0, q0)
    np.testing.assert_allclose(p, q)
    np.testing.assert_array_equal(s, delta)


def test_path_pairs_against_direct_resolvent_with_two_species():
    xyz, types = ni.nio.geometry()
    d = np.array([[0.17, -0.04, 0.06], [-0.12, 0.31, 0.26]])[(types == 2).astype(int)]
    phases = np.array([d, 0.75 * d])
    p = np.array([3.6, 5.4])
    rates = {"bare": np.zeros(2), "loss": np.array([0.16, 0.09])}
    spectra = ni.path_window(xyz, types, p, phases, rates)
    for key, rate in rates.items():
        direct = real_space.k_edge_chi(
            xyz, p, phases, cubic=True, leg_factor=ni.factor(rate)
        )
        np.testing.assert_allclose(spectra[key][1], direct.single, rtol=0, atol=1e-12)
    assert np.max(abs(spectra["bare"][0] - spectra["loss"][0])) > 1e-6


def test_replay_all_temperatures_and_archive():
    report = json.loads((HERE / "report.json").read_text())
    old = json.loads((ni.BASE / "report.json").read_text())
    path = HERE / "prediction.csv"
    assert ni.digest(path) == report["prediction_sha256"]
    scores = ni.evaluate(path)
    assert scores == report["scores"]
    for key in ("single", "full"):
        assert scores["elastic_" + key] == old["scores"][key]
    assert scores["feff10"] == old["scores"]["feff10"]
    assert all(check["passed"] for check in report["checks"].values())
    assert all(
        len(x[window]) == 11 for x in scores.values() for window in ("main", "common")
    )
    table = np.genfromtxt(path, names=True, delimiter=",")
    _, info = ni.inputs()
    p0, p, delta, rates = ni.propagation(ni.nio.GRID, info)
    np.testing.assert_allclose(table["p0_Ainv"], p0 / ni.ax.BOHR)
    np.testing.assert_allclose(table["p_Ainv"], p / ni.ax.BOHR)
    for name, rate in rates.items():
        np.testing.assert_allclose(table[name + "_rate_Ainv"], rate)
    np.testing.assert_allclose(
        table["exchange_delta_Ha"] + table["re_correlation_delta_Ha"], delta.real
    )
    np.testing.assert_allclose(table["im_delta_Ha"], delta.imag)


@pytest.mark.xfail(
    strict=True,
    reason="Static NiO single-pole self-energy misses the 300 K sign and crossing gate",
)
def test_dynamic_300k():
    assert ni.evaluate(HERE / "prediction.csv")["dynamic_full"]["main"]["300"]["passed"]
