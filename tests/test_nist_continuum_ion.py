"""Cross-charge controls for Bi, Th and U 2p3/2 → 2s."""

import json

import numpy as np
import pytest

from docs.nist_continuum import ion


@pytest.fixture(scope="module")
def data():
    return json.loads((ion.HERE / "ion.json").read_text())


def test_three_matched_nuclei(data):
    assert data["source_sha256"] == ion.sources()
    assert data["inputs"]["li_terms_eV"] == ion.TABLE
    assert data["inputs"]["esr_eV_u"] == ion.ESR
    r = ion.report(data["raw"])
    assert all(r["gates"][k] for k in ("trace", "closure", "dirac", "numerical"))
    np.testing.assert_allclose(
        [x["li_F"] for x in r["details"][1::2]], ion.LI_F, rtol=0, atol=0.00006
    )
    for x in data["raw"]:
        assert max(v["residual_Ha"] for v in x["residuals"].values()) < 1e-6
    with pytest.raises(ValueError):
        ion.score(data["raw"][0] | {"rms_fm": 5.86})
    with pytest.raises(ValueError):
        ion.report(data["raw"][:-1])


def test_no_double_count_or_standard_dependency(monkeypatch):
    terms = {**ion.TABLE, "screened_se": [100] * 3, "dirac": [100] * 3}
    baseline = ion.positions(92, 4527.884, 2.42, 0.76)
    monkeypatch.setattr(ion, "TABLE", terms)
    monkeypatch.setattr(ion, "TOTAL", [0] * 3)
    monkeypatch.setattr(ion, "EXPERIMENT", [])
    assert ion.positions(92, 4527.884, 2.42, 0.76) == baseline
    assert ion.positions(92, 4627.884, 2.42, 0.76)["He-Li"] == baseline["He-Li"]
    assert ion.positions(92, 4527.884, 3.42, 0.76)["He-Li"] == pytest.approx(
        baseline["He-Li"] - 1
    )
    with pytest.raises(ValueError):
        ion.positions(92, 4527.0, 2.42)
    with pytest.raises(ValueError):
        ion.positions(90, 4076.0, 2.2, 0.76)


def test_differential_closure_and_rounding(data):
    r = ion.report(data["raw"])
    summary = r["summary"]
    assert summary["bound"]["differential_eV"] == pytest.approx(50.27808676, abs=1e-7)
    assert summary["bound"]["li_mae_eV"] == pytest.approx(0.176019, abs=1e-6)
    assert r["sensitivity"]["screened_eV"] == pytest.approx(-1.65721324, abs=1e-7)
    assert r["gates"]["differential"]
    assert 0 < r["sensitivity"]["one_u_margin_eV"] < 0.001
    assert not r["sensitivity"]["robust_to_three_photon"]
    for b in summary:
        np.testing.assert_allclose(
            summary[b]["li_error_eV"],
            data["report"]["summary"][b]["li_error_eV"],
            rtol=0,
            atol=1e-8,
        )


def test_live_uranium_response():
    result = ion.score(ion.calculate(92, 120))
    assert result["analytic_meV"] < 0.5
    assert abs(result["dirac_error_eV"]) < ion.DIRAC_U[-1]
    assert result["branches"]["model"]["lines_eV"]["He-Li"] == pytest.approx(
        50.06499, abs=0.0005
    )


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Only Bi inside one experimental u"
)
def test_li_panel_one_u(data):
    assert data["report"]["summary"]["bound"]["li_within_1u"] == 3


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="He-like uranium +0.172 eV vs 0.166 eV"
)
def test_he_absolute_one_u(data):
    assert (
        abs(data["report"]["summary"]["bound"]["he_absolute_error_eV"])
        <= ion.ESR["He"][1]
    )
