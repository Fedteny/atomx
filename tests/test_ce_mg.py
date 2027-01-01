"""Matched neutral singlet states, spin sums, calibration boundary and space nesting."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_blocking, ce_ct, ce_defect, ce_mg
from scripts.experimental_sources import ce_mg as lab


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    db = tmp_path_factory.mktemp("ct") / "obs.sqlite"
    lab.build(db)
    data = json.loads(ce_blocking.BASE.read_bytes())
    assert data["experiment"] == lab.read(db)["ct"]
    edge = 1e7 / data["experiment"]["nm"] * HARTREE_EV / HARTREE_CM1
    assert data["onset_eV"] == edge
    assert list(data["results"]) == list(ce_mg.CASES)
    return data


def test_matched_defect_endpoints(report):
    old = json.loads(Path(ce_ct.__file__).with_suffix(".json").read_bytes())
    for key, row in report["results"].items():
        r = row["response"]
        line = r["tdhf"]["first_bright_ct"]
        assert line["multiplicity"] == 1 and line["oxygen_p_to_4f"] > 0.5
        assert r["n_ph"] == 53 * 128 and r["requested_roots"] == ce_ct.NROOTS
        assert row["minus_onset_eV"] == ce_mg.compare(r, report["onset_eV"])
        if key in ce_defect.COORDINATIONS:
            env = row["environment"]
            assert env["defect_charge"] == 0
            assert env["stationary"]["electrons"] == 106
            assert env["ewald_omitted"] == 23
        else:
            base = old["CeIV"][key]["response"]
            assert base["tdhf"]["first_bright_ct"]["first_root"] == line["first_root"]
            assert r["state_specific"]["one"]["relaxed_eV"] == pytest.approx(
                base["state_specific"]["relaxed_eV"], abs=1e-8, rel=0
            )


def test_unresolved_line_is_not_zero_energy():
    fake = {
        "tdhf": {"first_bright_ct": {"energy_eV": 4.0}},
        "state_specific": {"joint": {"status": "unresolved"}},
    }
    assert ce_mg.compare(fake, 3.0) == {"tdhf": 1.0, "joint": None}


def _check(r):
    assert r["status"] == "fixed NTO pairs"
    assert r["exclusion"] < 1e-9 and r["gradient_Ha"] < 1e-7
    assert r["stability"]["status"] == "positive definite"
    if r["optimize_coefficients"]:
        assert r["min_fidelity"] > 0.5 and r["coefficient_gradient_Ha"] < 1e-8
    a = np.asarray(r["amplitudes"])
    assert a @ a == pytest.approx(1, abs=1e-12, rel=0)
    mu = np.asarray(r["transition_dipole_au"])
    factor = (2 / 3) * r["relaxed_Ha"]
    assert factor * (mu @ mu) == pytest.approx(
        r["oscillator_strength"], abs=1e-14, rel=0
    )
    incoherent = factor * r["incoherent_dipole_norm2"] * r["spectator_overlap"] ** 2
    assert incoherent + r["interference_f"] == pytest.approx(
        r["oscillator_strength"], abs=1e-14, rel=0
    )


@pytest.mark.parametrize("key", ce_mg.CASES)
def test_coherent_relaxation_and_blocking(report, key):
    cases = report["results"][key]["response"]["state_specific"]
    assert list(cases) == list(ce_mg.PAIRS)
    for name, (n, opt) in ce_mg.PAIRS.items():
        r = cases[name]
        assert (r["pairs"], r["optimize_coefficients"]) == (n, opt)
        _check(r)
    assert cases["joint"]["relaxed_Ha"] <= cases["fixed"]["relaxed_Ha"]
    control = json.loads(Path(ce_blocking.__file__).with_suffix(".json").read_bytes())[
        "results"
    ][key]
    nested = control["nested"]
    for k, r in enumerate(nested, 1):
        _check(r)
        assert r["pairs"] == k and r["frame_pairs"] == 3 and r["frame_exclusion"] < 1e-9
    assert control["partition"] == ce_blocking.partition(cases, nested)
    assert nested[-1]["oscillator_strength"] == pytest.approx(
        cases["three"]["oscillator_strength"], abs=1e-10, rel=0
    )
    nested[-1]["relaxed_eV"] += 0.01
    with pytest.raises(ArithmeticError):
        ce_blocking.partition(cases, nested)
