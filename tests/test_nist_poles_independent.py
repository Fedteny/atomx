"""Unshifted 4f14 K-line predictions and an independent Ca branching observable."""

import numpy as np
import pytest

from docs.nist_p0 import compare
from docs.nist_poles import blind, feedback
from docs.nist_poles import independent as lab


def test_independent_panel():
    saved = compare.read(lab.OUT)
    assert lab.replay(saved["refs"]) == saved
    r = saved["report"]
    assert r["response_verified"] and r["increment_spread_eV"] < 1e-6
    assert len(r["errors_eV"]["sealed"]) == 2
    for n, obs in saved["refs"].items():
        for h in lab.xes.LINES:
            peak = r["predictions_eV"]["sealed"][n][h]
            after = r["predictions_eV"]["static_and_radiative"][n][h]
            measured = obs["lines"][h]["direct_eV"]
            assert peak < after < measured
    assert (
        r["errors_eV"]["static_and_radiative"]["Hg"]["splitting"]
        > r["errors_eV"]["sealed"]["Hg"]["splitting"]
    )


def test_do_not_mix_vacancy_endpoints():
    saved = compare.read(lab.OUT)
    mag = compare.read(feedback.OUT)
    orig = compare.read(blind.RAW)
    v = mag["cases"]["Yb"]["120"]
    v["K"]["original"] = v["L2"]["original"]
    with pytest.raises(ValueError):
        lab.panel(saved["refs"], orig, mag)


def test_failed_derivative_gate():
    mag = compare.read(feedback.OUT)
    orig = compare.read(blind.RAW)
    v = mag["cases"]["Hg"]["160"]["K"]
    v["derivative"]["analytic_Ha"][0] += 1e-3
    r = lab.panel(compare.read(lab.OUT)["refs"], orig, mag)
    assert not r["response_verified"]


def test_ca_total_intensity_and_mode_identity():
    v = compare.read(lab.CA)["cases"]["200"]["spectra"]["refined_3"]
    d = lab.calcium(v)
    assert abs(d["error"]) < lab.RATIO["uncertainty"]
    assert 0 < d["ratio"] - d["excluding_outer"] < 3e-6
    np.testing.assert_allclose(
        d["alpha"] + d["beta"], v["yield_integral"], atol=1e-12, rtol=0
    )
    v["areas"]["M3_E3"] = v["areas"].pop("M3_M2")
    with pytest.raises(ValueError):
        lab.calcium(v)


@pytest.mark.xfail(strict=True, reason="Blind Yb and Hg absolute energies still low")
def test_sealed_exceeds_srd():
    assert compare.read(lab.OUT)["report"]["jointly_better"]["sealed"]


@pytest.mark.xfail(
    strict=True, reason="Response reduces both centroid errors but Hg splitting worsens"
)
def test_response_exceeds_srd():
    assert compare.read(lab.OUT)["report"]["jointly_better"]["static_and_radiative"]


def test_filled_f_grid_and_all_positive_roots():
    from docs.nist_poles import refine

    data = compare.read(refine.OUT)
    r = refine.replay(data)
    assert r == data["report"]
    assert all(d["stable"] and d["drift_Ha"] < 1e-8 for d in r.values())
    assert all(len(d["increments_eV"]) == 4 for d in r.values())
    data["cases"]["Hg"]["200"]["corrections"]["12"]["counts"].pop("-13")
    with pytest.raises(ValueError):
        refine.replay(data)


def test_direct_stress_test_and_figure():
    from docs.nist_poles import panel

    rows = list(panel.rows())
    assert len(rows) == 12 and len({row[0] for row in rows}) == 12
    r = compare.read(lab.OUT)["report"]["signed_gap_sensitivity"]
    assert r["sealed"]["independent_direct_range_eV"][0] > 0
    low, high = r["static_and_radiative"]["independent_direct_range_eV"]
    assert low < 0 < high


def test_resolved_panel_excludes_ne_and_post_hoc_feedback():
    from docs.nist_poles import panel

    d = panel.overview()
    assert "Ne" not in d["all"]["elements"]
    assert d["blind"]["elements"] == ["Yb", "Hg"]
    assert d["all"]["line_wins"] == 7
    assert d["all"]["splitting_wins"] == 10
    assert d["blind"]["line_mae_eV"][0] == pytest.approx(
        compare.read(lab.OUT)["report"]["metrics"]["sealed"]["mae_eV"]
    )
    assert d["all"]["line_mae_eV"] == pytest.approx([1.05621435, 0.35791667])
    assert d["all"]["split_mae_eV"] == pytest.approx([0.15607265, 0.31133333])
