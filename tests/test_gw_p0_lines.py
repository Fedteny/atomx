"""Hold out complete ions and count distinct transitions separately."""

import json

import numpy as np
import pytest

from docs.gw_dyson import observations
from docs.gw_p0 import lines


def test_external_records_and_development_are_separate():
    d = lines.table()
    assert d == json.loads((lines.HERE / "lines.json").read_bytes())
    assert len(d["development"]) == 20
    assert sum(bool(r["error_f"]) for r in d["development"]) == 18
    assert sum(r["u"] is not None for r in d["development"]) == 8
    assert len(d["new"]) == 9
    for key in ("qed", "artemyev"):
        groups = [
            [abs(r["error_eV"][key]) for r in d["new"] if (r["z"], r["line"]) == (z, t)]
            for z in (22, 26)
            for t in ("w", "y")
        ]
        assert list(map(len, groups)) == [3, 1, 4, 1]
        np.testing.assert_allclose(
            d["independent"][key]["equal_line_mae_eV"],
            np.mean([np.mean(a) for a in groups]),
            rtol=1e-12,
        )
    assert set(lines.FROZEN).isdisjoint(x["z"] for x in d["development"])
    assert {(x["z"], x["line"]) for x in d["new"]} == {
        (22, "w"),
        (22, "y"),
        (26, "w"),
        (26, "y"),
    }
    assert [r["number"] for r in d["new"] if r["inside"]] == [20, 21, 38, 40]
    assert d["independent"]["qed"]["equal_line_mae_eV"] < 0.21
    for metric in ("mae_eV", "mae_f"):
        assert d["dev"]["qed"][metric] < d["dev"]["dc"][metric]
    assert d["dev"]["qed"]["maximum_eV"] > d["dev"]["dc"]["maximum_eV"]


def test_corrected_strengths_and_ground_response():
    rows = json.loads((lines.HERE / "ar.json").read_bytes())["cases"]
    r = next(r for r in rows if r["mesh"] == [2, 5, 14])["stages"]
    for n, x in observations.HE_F.items():
        assert abs(r["qed"]["strength"][2 * n - 3] - x.value) <= x.uncertainty
    assert abs(r["qed"]["fsum"] - 2) > abs(r["dc"]["fsum"] - 2)
    assert abs(r["qed"]["alpha"] - observations.HE_ALPHA.value) > abs(
        r["dc"]["alpha"] - observations.HE_ALPHA.value
    )
    for row in rows:
        for stage in row["stages"].values():
            norm = np.array(stage["primary_weight"])
            assert np.all((norm > 0) & (norm <= 1))
            assert np.min(stage["strength"]) >= 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ti and Fe predictions still miss 5 of 9 published intervals",
)
def test_all_new_measurements():
    assert all(r["inside"] for r in lines.table()["new"])
