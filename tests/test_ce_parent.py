"""Check both frozen geometry arms against their common inputs and measurements.

The paired full calculations are the live gate in ce_parent.run. Here we
independently rescore all ten outputs and reject invalid pairings.
"""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from atomx.reference_data import spectra
from docs.branch_physics import ce_joint, ce_parent, transfer
from scripts import experimental_spectra


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    root = ce_parent.ROOT
    data = json.loads((root / "ce_parent.json").read_text())
    joint = (root / "ce_joint.json").read_bytes()
    assert (
        hashlib.sha256(joint).hexdigest()
        == data["source"]["sha256"]["docs/branch_physics/ce_joint.json"]
    )
    prior = json.loads(joint)
    db = tmp_path_factory.mktemp("parent") / "obs.sqlite"
    spectra.create(db, experimental_spectra.records())
    obs = transfer.observations(db)
    for name in ("reference", "lines", "ns", "lmax", "cutoff_Ha"):
        assert data["ion"][name] == prior["ions"][str(ce_parent.NS)][name]
    for label, line in data["ion"]["lines"].items():
        expected = obs["asd-ce-3-" + label]
        assert abs(line["theory_cm1"] / expected - 1) < 0.01
    return data, prior, obs


def test_reference_identity_and_measured_errors(report):
    data, prior, obs = report
    for b in ce_joint.ORBITALS:
        pair = data["hosts"][b]
        for case in ce_parent.CASES:
            xyz = ce_parent.geometry(case)[4][:8]
            np.testing.assert_allclose(
                pair[case]["oxygen_bohr"], xyz, rtol=0, atol=1e-12
            )
        for aux, first in pair["control"]["results"].items():
            second = pair["B_dir"]["results"][aux]
            old = prior["hosts"][b]["results"][aux]["predictions"][str(ce_parent.NS)]
            assert (
                ce_parent._compare(second["bands"], old) == second["joint_difference"]
            )
            for arm in [first, second]:
                assert arm["references"]["polarized"]["electrons"] == 106
                assert arm["references"]["polarized"]["gradient_Ha"] < 1e-6
                assert arm["references"]["bath"]["oxygen_count"] == 160
                r = arm["bands"]
                for scan in (transfer.PRIMARY, transfer.SECOND):
                    measured = np.array([obs[f"{scan}-{i}"] for i in (1, 2)])
                    calc = r["bands_cm1"][:2]
                    np.testing.assert_allclose(
                        r[scan]["relative"], calc / measured - 1, rtol=0, atol=1e-13
                    )
                    assert r[scan]["spacing_error_cm1"] == pytest.approx(
                        (calc[1] - calc[0]) - (measured[1] - measured[0]), abs=1e-8
                    )
            diff = data["rotated_minus_control"][b][aux]
            assert ce_parent.difference(first, second) == diff
            delta = np.subtract(
                second["bands"]["bands_cm1"][:2], first["bands"]["bands_cm1"][:2]
            )
            np.testing.assert_allclose(
                diff["bands_and_spacing_cm1"],
                [*delta, delta[1] - delta[0]],
                rtol=0,
                atol=1e-8,
            )


def test_unmatched_cases_rejected(report):
    pair = report[0]["hosts"][ce_joint.ORBITALS[0]]
    base = pair["control"]["results"][ce_joint.FULL]
    direction = pair["B_dir"]["results"]
    with pytest.raises(ValueError, match="unmatched"):
        ce_parent.difference(base, direction[ce_joint.AUXILIARIES[0]])
    changed = deepcopy(direction[ce_joint.FULL])
    changed["projection"]["gas_4f_Ha"] += 1e-4
    with pytest.raises(ValueError, match="gas"):
        ce_parent.difference(base, changed)
    with pytest.raises(ArithmeticError, match="endpoint"):
        ce_parent._compare(base["bands"], changed["bands"])
    with pytest.raises(ValueError, match="control"):
        ce_parent.geometry("B")


@pytest.mark.parametrize("case", ce_parent.CASES)
def test_jkfit_vs_full_integrals(report, case):
    rows = report[0]["hosts"]["def2-svp"][case]["results"]
    exact = np.asarray(rows[ce_joint.FULL]["bands"]["bands_cm1"][:2])
    old, new = [
        np.abs(np.array(rows[key]["bands"]["bands_cm1"][:2]) / exact - 1)
        for key in ce_joint.AUXILIARIES
    ]
    assert np.all(new < old)
    assert max(new) < 0.01


@pytest.mark.parametrize("basis", ce_joint.ORBITALS)
@pytest.mark.parametrize("scan", [transfer.PRIMARY, transfer.SECOND])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="B directions with matched JKfit still miss the absolute crystal bands",
)
def test_absolute_jkfit_gate(report, basis, scan):
    rows = report[0]["hosts"][basis]["B_dir"]["results"]
    assert (
        np.max(np.abs(rows[ce_joint.AUXILIARIES[1]]["bands"][scan]["relative"])) < 0.01
    )
