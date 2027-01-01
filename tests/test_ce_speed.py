"""Reconstruct energy differences and reject changed states, independent of timing."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_speed, ce_vertex, transfer
from scripts.experimental_sources import ce_efg


@pytest.fixture(scope="module")
def runs():
    return json.loads(Path(ce_speed.__file__).with_suffix(".json").read_bytes())["runs"]


def _dummy():
    # Production compares full arrays before release. Only their discrepancies persist.
    return {k: np.eye(2) for k in ("dm", "gas_dm", "hcore", "field")}


def test_order_and_physics(runs, tmp_path):
    assert [x["method"] for x in runs] == [m for group in ce_speed.ORDER for m in group]
    db = tmp_path / "efg.sqlite"
    ce_efg.build(db)
    for row in runs:
        checks = ce_speed.compare(row, runs[0], _dummy(), _dummy())
        for k, value in checks.items():
            if k in _dummy():
                assert row["error"][k] < 1e-10
            else:
                assert row["error"][k] == value
        assert row["ground"]["polarization"]["dipole_residual"] < 1e-10
        assert row["ground"]["polarization"]["fock_check_Ha"] < 1e-8
        assert row["ion"]["max_moment_relative_error"] < 1e-10
        shifts = []
        for k in ("gas", "cluster"):
            a = row["relaxation"][k]
            assert len(a) == 3
            shifts.append(np.array([s["relaxation_Ha"] for s in a]))
        delta = shifts[1] - shifts[0]
        np.testing.assert_allclose(delta, row["differential_Ha"], rtol=0, atol=1e-13)
        calc = row["mean_field"]["bands_cm1"][:2] + (delta[1:] - delta[0]) * HARTREE_CM1
        np.testing.assert_allclose(calc, row["relaxed_cm1"], rtol=0, atol=1e-8)
        obs = ce_vertex.score(row["ion"], db)
        assert row["scores"] == transfer._score_pair(row["relaxed_cm1"], obs)


@pytest.mark.parametrize(
    "field", ["basis", "poles", "weight", "gradient", "common", "off_diagonal"]
)
def test_no_cancellation_loophole(runs, field):
    a = deepcopy(runs[1])
    arrays = _dummy()
    if field == "basis":
        a["ground"]["gas"]["basis_sha256"] = "different"
    elif field == "poles":
        a["ion"]["states"][0]["poles"] += 1
    elif field == "weight":
        a["ion"]["states"][1]["residue"] += 1e-6
    elif field == "gradient":
        a["ground"]["cluster"]["gradient_Ha"] = 1e-5
    elif field == "common":
        for state in a["relaxation"]["cluster"]:
            state["relaxation_Ha"] += 0.001
    else:
        arrays["field"][1, 0] += 0.01
    with pytest.raises(ArithmeticError):
        ce_speed.compare(a, runs[0], arrays, _dummy())
