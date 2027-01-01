"""Single-coordinate checks independent of a reference onset or linewidth."""

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from atomx.embedding.vibronic import poisson_fc
from docs.branch_physics import ce_ct_vib as vib


def test_decoupled_limit_and_zero_temperature():
    vertical = np.array([0.15, 0.35])
    mu = np.array([[0.5, 0.1, 0.2], [-0.3, 0.1, 0.2]])
    mass = 10000.0
    k = 1.0
    omega = np.sqrt(k / mass)
    slope = np.array([-0.13, 0.17])
    out = vib.spectrum(vertical, mu, np.diag(slope), k, mass, 80)
    energies = np.array(out["energy_eV"]) / HARTREE_EV
    weights = np.array(out["oscillator_strength"])
    for j in range(2):
        relaxation = slope[j] ** 2 / (2 * k)
        progress = vertical[j] - relaxation + omega * np.arange(14)
        strengths = (
            2 * progress * (mu[j] @ mu[j]) * poisson_fc(relaxation / omega, 13) / 3
        )
        idx = np.argmin(abs(energies[:, None] - progress), axis=0)
        np.testing.assert_allclose(energies[idx], progress, atol=1e-12, rtol=0)
        np.testing.assert_allclose(weights[idx], strengths, atol=1e-12, rtol=0)


def test_both_electronic_phases_and_moments():
    vertical = np.array([0.19, 0.23])
    mu = np.array([[0.5, 0.1, 0.2], [-0.3, 0.1, 0.2]])
    slope = np.array([[0.13, 0.04], [0.04, -0.1]])
    k, m = 2.0, 50000.0
    sign = np.diag([-1, 1])
    out = vib.spectrum(vertical, mu, slope, k, m, 64)
    inv = vib.spectrum(vertical, sign @ mu, sign @ slope @ sign, k, m, 64)
    for key in ("energy_eV", "oscillator_strength"):
        np.testing.assert_allclose(out[key], inv[key], atol=1e-12, rtol=0)
    # First energy moment of oscillator strength measures H^2 on the
    # initial number state, including both signs of the electronic mixing.
    expected = (
        2
        / 3
        * (
            np.sum((vertical[:, None] * mu) ** 2)
            + np.sum((slope @ mu) ** 2) / (2 * np.sqrt(k * m))
        )
    )
    assert np.dot(
        out["energy_eV"], out["oscillator_strength"]
    ) / HARTREE_EV == pytest.approx(expected, abs=1e-13, rel=0)
    incoherent = vib.spectrum(vertical, mu, sign @ slope @ sign, k, m, 64)
    assert (
        np.max(
            abs(
                np.subtract(
                    incoherent["oscillator_strength"], out["oscillator_strength"]
                )
            )
        )
        > 1e-4
    )
    with pytest.raises(ValueError, match="invalid"):
        vib.spectrum(vertical, mu, slope, -k, m, 64)


def test_polar_transport():
    rng = np.random.default_rng(46)
    u = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    v = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    sigma = np.linspace(0.85, 1.0, 6)
    a = (u * sigma) @ v.T
    rotation, w = vib._polar(a)
    np.testing.assert_allclose(rotation, u @ v.T, rtol=0, atol=1e-12)
    assert w == pytest.approx(0.85**2)
    with pytest.raises(ValueError, match="frame"):
        vib._polar(a * 0.1)


def test_clamped_sticks_and_resolution():
    import json
    from pathlib import Path

    p = Path(vib.__file__).resolve()
    data = json.loads(p.with_suffix(".json").read_bytes())
    parent = json.loads(p.with_name("ce_ct_mix.json").read_bytes())
    assert data["sha256"][str(p.relative_to(p.parents[2]))] == vib.ce_structure.sha(p)
    assert data["sha256"]["docs/branch_physics/ce_ct_mix.json"] == vib.ce_structure.sha(
        p.with_name("ce_ct_mix.json")
    )
    assert data["onset_eV"] == parent["onset_eV"]
    assert data["observation"] == parent["observation"]
    assert data["wall_s"] > 0 and data["load_ok"] == (max(data["load"]) < 16)
    for case, ref in zip(data["results"], parent["results"], strict=True):
        assert ref["constrained"] == case["constrained"]
        assert case["mass_me"] > 0 and case["curvature_relative_error"] < 1e-3
        assert case["slope_relative_error"] < 1e-3
        for scale, check in zip(vib.STEPS, case["checks"], strict=True):
            assert check["curvature_Ha_bohr2"] > 0
            for q, pt in zip((-scale, scale), check["points"], strict=True):
                assert pt["q_bohr"] == q
                assert pt["ground"]["electrons"] == 106
                assert pt["ground"]["gradient_Ha"] < 1e-6
                assert pt["polarization"]["dipole_residual"] < 1e-10
                assert min(pt["occupied_min_cos2"], pt["virtual_min_cos2"]) > 0.5
                assert pt["metric_error"] < 1e-9
        out = case["sticks"]
        assert case["cutoff_errors"]["energy_eV"] < 1e-8
        assert case["cutoff_errors"]["oscillator_strength"] < 1e-10
        omega = np.sqrt(check["curvature_Ha_bohr2"] / case["mass_me"]) * HARTREE_EV
        assert out["omega_eV"] == pytest.approx(omega)
        c = ref["panels"][0]["ensemble"]["roots"]
        assert case["vertical_eV"] == pytest.approx([a["energy_eV"] for a in c])
        assert abs(out["sum_f"] - sum(a["oscillator_strength"] for a in c)) < 1e-11
        assert out["sum_f"] == pytest.approx(
            sum(out["oscillator_strength"]), abs=1e-10, rel=0
        )
        assert len(out["energy_eV"]) == len(out["oscillator_strength"]) == 256
        assert min(out["oscillator_strength"]) >= 0 and np.all(
            np.diff(out["energy_eV"]) >= 0
        )
        assert out["energy_eV"][0] < case["vertical_eV"][0]
