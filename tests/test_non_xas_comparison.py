"""Cross-channel regression. Missing experiments and failed controls stay visible."""

from copy import deepcopy

import numpy as np
import pytest

from docs.non_xas import compare


def test_paired_comparison_and_display():
    live = compare.report()
    frozen = compare.read("comparison")
    assert live["inputs"] == frozen["inputs"]
    assert live["matched_ids"] == frozen["matched_ids"]
    assert len(set(live["matched_ids"])) == 37
    assert live["XFEL"]["matched_charge_experiment"] is None
    assert len(live["panels"]) == 10
    for a, b in zip(live["panels"], frozen["panels"], strict=True):
        assert a["label"] == b["label"]
        np.testing.assert_allclose(a["series"], b["series"], atol=2e-7, rtol=0)
        x, obs, *models = np.array(b["series"])
        assert np.all(np.diff(x) > 0)
        np.testing.assert_allclose(
            b["R"],
            [np.sum((v - obs) ** 2) / np.sum(obs**2) for v in models],
            atol=2e-7,
            rtol=0,
        )
    assert live["XPS"]["lines"] == 16


def test_measurement_drift():
    rows = list(compare.records())
    ids = deepcopy(compare.read("eels")["experiment_sha256"])
    ids["21611"] = ids["21614"]
    with pytest.raises(ValueError, match="scan mismatch"):
        compare.measurements(rows, ids)
    with pytest.raises(ValueError, match="unmatched score grid"):
        compare.window("test", [2, 1], [1, 2], [1, 2], [1, 2], ["a", "b", "c"], "eV")
