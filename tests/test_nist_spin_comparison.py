"""Signed doublet invariants and the five-pair experimental gate."""

import json

import numpy as np
import pytest

from docs.nist_spin import compare, qed
from docs.non_xas import xes


def read(name):
    return json.loads((compare.HERE / (name + ".json")).read_bytes())


def test_replay_experiment_and_theory_masks():
    data = compare.run()
    assert data == read("comparison")
    assert data["magnetic_numerical_pass"]
    for rows in data["direct_error_eV"].values():
        assert rows.keys() == xes.PANEL.keys() - {"Ne"}
    for rows in data["theory_difference_eV"].values():
        assert rows.keys() == xes.PANEL.keys()
    base = xes.replay(json.loads((xes.HERE / "xes.json").read_bytes()))
    scores = data["vs_direct"]
    for model, ref in (("baseline", "full"), ("NIST", "nist")):
        for key in compare.GATES:
            assert scores[model][key] == pytest.approx(
                base["summary"][ref][key], abs=1e-10
            )
    assert scores["all_shabaev"]["beats_baseline"]
    assert scores["all_welton"]["beats_baseline"]
    assert (
        scores["all_shabaev"]["fixed_centroid_mae_floor_eV"] > scores["NIST"]["mae_eV"]
    )
    assert max(row["max_grid_change_eV"] for row in scores.values()) < 1e-3


def test_spin_orbit_sign_and_tight_l1_bounds():
    # An l=1 one-electron spin-orbit term has shifts -ζ and ζ/2.
    pair = compare.doublet(8.0, 11.0)
    assert pair["centroid"] == 10.0
    assert pair["splitting"] == 3.0
    for x, y in [(0, -3), (4, 0), (2, -1), (-3, 4), (0, 0)]:
        pair = compare.doublet(x, y)
        c, d = pair["centroid"], pair["splitting"]
        np.testing.assert_allclose([c - 2 * d / 3, c + d / 3], [x, y], atol=1e-15)
        fixed_c = compare.score({"a": compare.doublet(0, 1.5 * c)})
        fixed_d = compare.score({"a": compare.doublet(0, d)})
        val = compare.score({"a": pair})
        for key, bound in [
            ("fixed_centroid_mae_floor_eV", fixed_c),
            ("fixed_splitting_mae_floor_eV", fixed_d),
        ]:
            assert val[key] == pytest.approx(bound["mae_eV"])
            assert val[key] <= val["mae_eV"]
    with pytest.raises(ValueError, match="nonfinite"):
        compare.doublet(1, np.nan)


def test_no_double_counting_or_mismatched_spinors():
    holes = read("qed")["cases"]["Kr"]["120"]
    field = read("breit")["cases"]["Kr"]["120"]
    assert "all_shabaev" not in compare.join(holes, field, False, "KL2")
    field["lines"]["KL2"]["corrected_eV"] += qed.line(holes, "KL2")["wk_eV"]
    with pytest.raises(ValueError, match="duplicate"):
        compare.join(holes, field, True, "KL2")
    field["states"]["K"]["spinor_sha256"] = holes["L2"]["spinor_sha256"]
    with pytest.raises(ValueError, match="spinor"):
        compare.join(holes, field, True, "KL3")


@pytest.mark.xfail(
    strict=True, reason="Resolved absolute and interval errors still exceed NIST"
)
def test_absolute_and_splitting_better_than_nist():
    assert read("comparison")["vs_direct"]["all_shabaev"]["beats_NIST"]
