"""Replay and falsification tests for the fixed K-alpha experiment."""

import copy

import numpy as np
import pytest

from docs.nist_p0 import compare, complete, kl
from docs.non_xas import xes


def read(name):
    return compare.read(kl.HERE / (name + ".json"))


def test_full_panel_signed_energies_and_reference_mask():
    d = compare.run()
    assert d == read("comparison")
    refs = compare.read(xes.HERE / "nist.json")
    for model, values in d["energies_eV"].items():
        assert set(values) == set(xes.PANEL)
        direct = d["direct_error_eV"][model]
        assert set(direct) == set(xes.PANEL) - {"Ne"}
        for name, row in direct.items():
            a, b = [
                values[name][k] - refs[name]["lines"][k]["direct_eV"] for k in xes.LINES
            ]
            assert row["centroid"] == pytest.approx((a + 2 * b) / 3)
            assert row["splitting"] == pytest.approx(b - a)
    m = d["vs_direct"]
    assert m["unclipped"]["numerical_pass"] and m["unclipped"]["beats_previous"]
    assert m["unclipped"]["lower_than_nist_lines"] == 6
    assert m["unclipped"]["mae_eV"] < m["NIST"]["mae_eV"]
    assert m["unclipped"]["max_eV"] > m["NIST"]["max_eV"]
    assert m["without_open"]["split_mae_eV"] > m["primary"]["split_mae_eV"]
    for v in d["shifts_eV"]["unclipped"].values():
        for k in ("centroid", "splitting", *xes.LINES):
            expected = (
                v["particle"][k] + v["closed"][k] + v["open_pv"][k] - v["scalar"][k]
            )
            assert v["beyond_spherical"][k] == pytest.approx(expected, abs=1e-12, rel=0)


def test_experiment_shifts_do_not_change_the_calculation():
    refs = compare.read(xes.HERE / "nist.json")
    refs["Mg"]["lines"]["KL2"]["direct_eV"] += 1
    old = compare.old.run()
    d = compare.summarize(read("kl"), read("complete"), old, refs)
    original = read("comparison")
    assert d["energies_eV"] == original["energies_eV"]
    for key in d["direct_error_eV"]:
        before = original["direct_error_eV"][key]["Mg"]
        after = d["direct_error_eV"][key]["Mg"]
        assert after["KL2"] == pytest.approx(before["KL2"] - 1)
        assert after["KL3"] == before["KL3"]
    refs["Ne"]["lines"]["KL2"]["blend"] = ""
    with pytest.raises(ValueError, match="mask"):
        compare.summarize(read("kl"), None, old, refs)


def test_unstable_mean_ranking_and_leave_one_element_out():
    d = read("comparison")
    test = d["sensitivity"]
    lo, hi = test["independent_direct_range_eV"]
    assert lo < test["atomx_minus_nist_MAE_eV"] < 0 < hi
    pairs = d["direct_error_eV"]
    for omit, expected in test["omit_one_element_eV"].items():
        q = [
            abs(row[k]) - abs(pairs["NIST"][name][k])
            for name, row in pairs["unclipped"].items()
            if name != omit
            for k in xes.LINES
        ]
        assert np.mean(q) == pytest.approx(expected, abs=1e-12, rel=0)
    assert sum(x > 0 for x in test["omit_one_element_eV"].values()) == 3


def test_source_and_spinor_identity_guards():
    base = read("kl")
    extra = read("complete")
    bad = copy.deepcopy(extra)
    bad["cases"]["Kr"]["unclipped"]["spinor_sha256"] = extra["cases"]["Zn"][
        "unclipped"
    ]["spinor_sha256"]
    with pytest.raises(ValueError, match="reference"):
        complete.validate(bad, base)
    base["sources"].pop("src/atomx/methods/mbpt.py")
    with pytest.raises(ValueError, match="source"):
        kl.validate(base)


@pytest.mark.xfail(
    strict=True, reason="K-particle high-energy tail fails the original 10 meV gate"
)
def test_primary_cutoff_is_converged():
    assert read("comparison")["vs_direct"]["primary"]["numerical_pass"]


@pytest.mark.xfail(
    strict=True,
    reason="Ca KL3 exceeds the worst NIST error on the resolved ten-line panel",
)
def test_all_three_nist_gates():
    assert read("comparison")["vs_direct"]["unclipped"]["beats_NIST"]


def test_fresh_prediction_and_paired_timing_scope():
    from pathlib import Path

    from docs.nist_p0 import perf

    result = read("timing")
    live = result["live"]["result"]
    archive = read("comparison")
    for key, sha in live["sources"].items():
        assert xes.digest(xes.ROOT / key) == sha
    for n in xes.PANEL:
        for k, value in live["energies_eV"][n].items():
            assert value == pytest.approx(
                archive["energies_eV"]["unclipped"][n][k], rel=0, abs=1e-8
            )
    p = result["paired"]
    assert p["driver_sha256"] == xes.digest(Path(perf.__file__))
    rows = p["samples"]
    assert [r["batched"] for r in rows] == [False, True, True, False] * 2
    assert p["median"]["load_gate"] and max(r["load1"] for r in rows) < perf.LIMIT
    assert len({r["spinor"] for r in rows}) == 1
    for r in rows:
        np.testing.assert_allclose(
            r["values_Ha"], rows[0]["values_Ha"], rtol=0, atol=1e-9
        )
    for key in ("wall_s", "after_df_s"):
        np.testing.assert_allclose(
            p["median"][key],
            [
                np.median([r[key] for r in rows if r["batched"] == b])
                for b in [False, True]
            ],
        )
