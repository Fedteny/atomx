"""Re-score the measured YAG:Ce,Mg positions and audit all six defect arms."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_ct
from scripts.experimental_sources import ce_mg


@pytest.fixture(scope="module")
def report():
    return json.loads(Path(ce_ct.__file__).with_suffix(".json").read_text())


def test_additive_catalog_and_tamper_detection(tmp_path, report):
    path = tmp_path / "yag.sqlite"
    obs = ce_mg.build(path)
    assert obs == report["experiment"]
    assert len({r["metadata"]["scan_id"] for r in obs.values()}) == 1
    assert {k: v["nm"] for k, v in obs.items()} == {"ct": 330, "5d1": 458, "5d2": 340}
    assert obs["ct"]["metadata"]["channel"] == "absorption onset"
    with sqlite3.connect(path) as con:
        con.execute(
            "UPDATE spectra SET channel='peak' WHERE id=?",
            (obs["ct"]["metadata"]["id"],),
        )
    with pytest.raises(ValueError, match="observable"):
        ce_mg.read(path)
    with sqlite3.connect(path) as con:
        con.execute(
            "UPDATE spectra SET channel='absorption onset' WHERE id=?",
            (obs["ct"]["metadata"]["id"],),
        )
        con.execute(
            "UPDATE points SET x=332 WHERE spectrum_id=?",
            (obs["ct"]["metadata"]["id"],),
        )
    with pytest.raises(ValueError, match="numerical"):
        ce_mg.read(path)


def test_separate_charge_sectors(report):
    expected = 1e7 / 330 * HARTREE_EV / HARTREE_CM1
    assert report["CeIV_edge_eV"] == pytest.approx(expected)
    bands = report["CeIII"]
    assert len(bands["relative"]) == 15
    np.testing.assert_allclose(bands["observed_cm1"], 1e7 / np.array([458, 340]))
    series = json.loads(Path(ce_ct.__file__).with_name("ce_joint.json").read_text())
    for key, expected_pair in bands["relative"].items():
        basis, aux, ns = key.split("/")
        pred = series["hosts"][basis]["results"][aux]["predictions"][ns]
        relative = np.divide(pred["bands_cm1"][:2], bands["observed_cm1"]) - 1
        np.testing.assert_allclose(expected_pair, relative, rtol=0, atol=1e-13)


def test_defect_states_and_strengths(report):
    assert report["CeIV"].keys() == ce_ct.CASES.keys()
    for name, row in report["CeIV"].items():
        ref = row["environment"]
        assert ref["defect_charge"] == int(name.startswith("Al"))
        assert ref["ewald_omitted"] == 23
        assert ref["stationary"]["electrons"] == 106
        assert ref["bath"]["oxygen_count"] == 160
        assert ref["bath"]["dipole_residual"] < 1e-10
        assert ref["bath"]["gradient_Ha"] < 1e-6
        r = row["response"]
        assert r["n_ph"] == 53 * (ref["stationary"]["nao"] - 53)
        assert ce_ct.compare(r, report["CeIV_edge_eV"]) == row["comparison"]
        for theory in ("independent", "rpa", "tdhf"):
            d = r[theory]
            if theory != "independent":
                assert d["residual_Ha"] < 1e-8 and d["metric_error"] < 1e-10
            lines = d["lines"]
            assert sum(l["multiplicity"] for l in lines) == d["n_roots"] >= 96
            assert np.all(np.diff([l["energy_eV"] for l in lines]) > 0)
            strengths = np.array([np.trace(l["f_tensor"]) / 3 for l in lines])
            np.testing.assert_allclose(
                strengths.cumsum(), [l["cumulative_f"] for l in lines]
            )
            ct = [l for l in lines if l["oxygen_p_to_4f"] >= 0.5]
            assert d["first_bright_ct"] == next(
                l for l in ct if l["oscillator_strength"] > 1e-10
            )
            assert sum(l["oscillator_strength"] for l in ct) == pytest.approx(
                d["ct_strength"]
            )
            assert d["ct_strength"] <= d["low_mode_f"] <= d["all_mode_f"]
        first = r["tdhf"]["first_bright_ct"]
        decomp = first["decomposition_Ha"]
        assert sum(decomp[k] for k in ("gap", "J", "K", "L", "bath")) == pytest.approx(
            first["energy_Ha"], abs=1e-8
        )
        pair = r["state_specific"]
        for v in (pair, pair["clamped"]):
            assert v["gradient_Ha"] < 1e-7 and v["exclusion"] < 1e-9
            assert v["orbital_gap_Ha"] - v["direct_Ha"] + 2 * v[
                "exchange_Ha"
            ] == pytest.approx(v["frozen_Ha"], abs=1e-10)
            assert v["initial_Ha"] == pytest.approx(
                v["frozen_Ha"] + v["initial_bath_Ha"], abs=1e-8
            )
            assert v["initial_Ha"] >= v["relaxed_Ha"] > 0
        assert pair["relaxed_eV"] <= pair["clamped"]["relaxed_eV"]


def test_unassigned_and_incomplete_window_are_not_zeros():
    d = dict(lines=[dict(energy_eV=3.0)], first_bright_ct=None)
    response = dict(
        independent=d, rpa=d, tdhf=d, state_specific={"status": "no_bright_ct"}
    )
    for v in ce_ct.compare(response, 4.0).values():
        assert v == dict(
            covers_edge=False, f_below_edge=None, first_bright_minus_edge_eV=None
        )
