"""Portable Ne XFEL audit. No private SCF checkpoints or XATOM installation."""

import json
from copy import deepcopy
from math import erfc, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import physical_constants

from docs.non_xas import xfel


@pytest.fixture
def record():
    return json.loads(Path(xfel.__file__).with_suffix(".json").read_text())


def distributions(model):
    assert 0 <= model["independent_max_difference"] <= 1e-7
    rows = model["sweep"]
    assert [r["fluence_au"] for r in rows] == [1, 3, 10, 30, 100, 300, 1000]
    p = np.array([r["population"] for r in rows])
    assert p.shape == (7, 11) and np.isfinite(p).all() and p.min() >= -1e-9
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        p @ np.arange(11), [r["mean_charge"] for r in rows], rtol=0, atol=1e-10
    )
    for row in rows:
        assert row["min_population"] >= -1e-9
        for k in ("neutral_residual", "conservation", "charge_residual"):
            assert 0 <= row[k] <= 1e-8
    return p


def test_matched_thresholds(record):
    assert record["script_sha256"] == xfel.digest(xfel.__file__)
    assert record["archive_sha256"] == xfel.ARCHIVE
    assert record["reference_sha256"] == xfel.REFERENCE
    assert record["xatom_orbital_output_sha256"] == xfel.RAW
    assert record["xatom_K_eV"] == xfel.KSHELL
    assert 0 <= record["native_PI_max_relative_drift"] <= 1e-5
    rows = record["matched_K"]
    assert len({r["key"] for r in rows}) == 12
    np.testing.assert_array_equal(
        np.bincount([r["charge"] for r in rows]), [1, 2, 3, 3, 3]
    )
    for row in rows:
        q = row["charge"]
        assert row["xatom_K_eV"] == xfel.KSHELL[q] < 1000
        assert row["matched_K_cm2"] > 0
        assert (row["native_K_eV"] > 1000) == (q == 4) == (row["native_K_cm2"] == 0)


def test_distribution_scores(record):
    models = record["models"]
    assert set(models) == {"native", "A", "B", "AB", "Gu"}
    score = record["score"]
    reference = np.array([r["pop_end"] for r in score["xatom"]])
    reference /= reference.sum(axis=1, keepdims=True)
    for model in models.values():
        delta = distributions(model) - reference
        # Equal total mass makes the sum of positive differences equal to TV.
        tv = np.maximum(delta, 0).sum(axis=1)
        errors = delta @ np.arange(11)
        np.testing.assert_allclose(
            tv, [r["TV"] for r in model["sweep"]], atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            errors, [r["delta_q"] for r in model["sweep"]], atol=1e-11, rtol=0
        )
        assert model["mean_TV"] == pytest.approx(tv.mean(), abs=1e-11)
        assert model["mae_q"] == pytest.approx(abs(errors).mean(), abs=1e-11)
    replay = deepcopy(models)
    updated = xfel.evaluate(replay)
    assert updated["xatom"] == score["xatom"]
    for key in ("change_A", "change_B", "interaction", "fraction_A"):
        assert updated[key] == pytest.approx(score[key], abs=1e-11)
    for key in ("half_gap", "improves_both"):
        assert updated[key] == score[key]
    for name, model in replay.items():
        for key in ("mean_TV", "mae_q"):
            assert model[key] == pytest.approx(models[name][key], abs=1e-11)
    assert score["improves_both"] and not score["half_gap"]
    assert score["fraction_A"] == pytest.approx(0.4267233, abs=1e-6)


def test_both_bandwidths_and_both_quadratures(record):
    assert [b["fwhm_eV"] for b in record["bandwidth"]] == [5, 10]
    base = distributions(record["models"]["native"])
    for band in record["bandwidth"]:
        hi, lo = (distributions(band[k]) for k in ("high", "low"))
        delta = (hi - base) @ np.arange(11)
        np.testing.assert_allclose(delta, band["change_q"], rtol=0, atol=1e-11)
        assert abs(delta[0]) < 0.001 and delta[-1] >= 0.25 and band["gate"]
        assert band["converged"] and 0 <= band["max_change_cm2"] < 1e-24
        assert band["max_change_probability"] == pytest.approx(
            abs(hi - lo).max(), abs=1e-15
        )
        assert abs(hi - lo).max() < 1e-4
        assert len(band["near"]) == {5: 10, 10: 13}[band["fwhm_eV"]]
        sigma = band["fwhm_eV"] / sqrt(8 * np.log(2))
        for edges in band["near"].values():
            for edge in edges:
                z = (edge["threshold_eV"] - 1000) / sigma
                assert edge["above"] == pytest.approx(
                    erfc(z / sqrt(2)) / 2, rel=1e-12, abs=0
                )
                assert edge["sigma_cm2"] > 0


def test_widths_and_independent_units(record):
    exp = record["experimental_anchors"]
    assert exp["doi"] == "10.3847/1538-4357/836/2/166"
    hbar = physical_constants["reduced Planck constant in eV s"][0]
    a = exp["auger_per_s"] * hbar
    g = exp["radiative_per_s"] * hbar
    neutral = next(r for r in record["matched_K"] if r["charge"] == 0)
    expected = {
        "total_eV": (a + g, 0.261, 0.005),
        "auger_eV": (a, 0.257, 0.006),
        "radiative_eV": (g, 0.0036, 0.0005),
        "yield": (g / (a + g), 0.0138, 0.0021),
        "neutral_K_eV": (neutral["native_K_eV"], 870.23, 0.18),
    }
    assert exp["observables"].keys() == expected.keys()
    for name, (model, value, error) in expected.items():
        row = exp["observables"][name]
        assert row["model"] == pytest.approx(model, rel=1e-8)
        assert (row["experiment"], row["uncertainty"]) == (value, error)
        assert row["within"] == (abs(model - value) <= error)
    assert {name for name, row in exp["observables"].items() if row["within"]} == {
        "yield",
        "radiative_eV",
    }


def test_incomplete_scoring_and_source_drift_are_rejected(record, tmp_path):
    record["models"]["AB"]["sweep"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        xfel.evaluate(record["models"])
    changed = tmp_path / "reference.json"
    changed.write_text("{}")
    with pytest.raises(ValueError, match="changed input"):
        xfel.verified(changed, xfel.REFERENCE)


def test_edge_exactly_at_center_has_half_the_incident_photons(monkeypatch):
    result = SimpleNamespace(
        subshells=[SimpleNamespace(n=1, kappa=-1, occupation=2, label="1s1/2")]
    )

    def cross_section(_, energies, **kwargs):
        assert np.min(energies) > 1000
        return SimpleNamespace(sigma_by_orbital_a0_sq={"1s1/2": np.ones_like(energies)})

    monkeypatch.setattr(xfel, "subshell_photoionization", cross_section)
    row = {"thresholds_eV": {"1s1/2": 1000}}
    _, high, near = xfel.averaged_edges(result, row, 5)
    assert near[0]["above"] == 0.5
    assert high["1,-1"] / xfel.CM2 == pytest.approx(0.5, abs=1e-12)
    row["thresholds_eV"]["1s1/2"] = 1050
    assert xfel.averaged_edges(result, row, 5) == ({"1,-1": 0}, {"1,-1": 0}, [])
