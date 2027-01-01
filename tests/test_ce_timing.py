"""Verify the compared physical states without asserting a machine speed."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_timing


@pytest.fixture(scope="module")
def runs():
    report = json.loads(Path(ce_timing.__file__).with_suffix(".json").read_text())
    return report["runs"]


def test_equivalent_treatment_of_all_six_attachments(runs):
    assert [r["method"] for r in runs] == [
        "batch",
        "serial",
        "serial",
        "batch",
        "batch",
        "serial",
    ]
    for run in runs:
        assert ce_timing.compare(run, runs[0]) == run["error"]
        shifts = []
        for key in ("gas", "cluster"):
            states = run["relaxation"][key]
            assert len(states) == 3
            shifts.append(np.array([s["relaxation_Ha"] for s in states]))
            if run["method"] == "batch":
                counts = run["relaxation"]["batch"][key]["cycles_batch_sizes"]
                assert counts == [
                    sum(s["cycles"] > t for s in states) for t in range(len(counts))
                ]
                assert len(counts) == max(s["cycles"] for s in states)
        delta = shifts[1] - shifts[0]
        np.testing.assert_allclose(run["differential_Ha"], delta, rtol=0, atol=1e-13)
        bands = (
            run["mean_field"]["bands_cm1"][:2] + (delta[1:] - delta[0]) * HARTREE_CM1
        )
        np.testing.assert_allclose(run["relaxed_cm1"], bands, rtol=0, atol=1e-8)
        for sample in run["scores"].values():
            np.testing.assert_allclose(
                bands / sample["observed_cm1"] - 1,
                sample["relative"],
                rtol=0,
                atol=1e-12,
            )


@pytest.mark.parametrize(
    "field", ["initial", "gradient_Ha", "relaxation_Ha", "cycles", "exclusion"]
)
def test_stationarity_and_state_identity_before_speed(field, runs):
    row = deepcopy(runs[1])
    if field == "initial":
        row["cluster"]["basis_sha256"] = "wrong"
    else:
        # A common energy offset could cancel in both transition energies.
        for state in row["relaxation"]["cluster"]:
            state[field] += 1
    with pytest.raises(ArithmeticError):
        ce_timing.compare(row, runs[0])
