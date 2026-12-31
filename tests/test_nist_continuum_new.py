"""Preselected eight unblended LM lines and separate K-line checks."""

import pytest

from docs.nist_continuum import ba, new, score
from docs.nist_p0 import compare


def test_new_channels():
    data = compare.read(ba.HERE / "new.json")
    report = score.replay("new", data)
    assert report["numerical_pass"]
    assert sum(len(x["lines"]) for x in data["observations"].values()) == 8
    for n, (a, b) in new.PANEL.items():
        d = report["errors_eV"]["atomx"][n]
        assert d["interval"] == pytest.approx(d[a] - d[b], abs=1e-10)
        t = report["controls"][n]
        assert abs(t["direct_eV"] - t["cross_eV"]) <= t["uncertainty_sum_eV"]
    data["observations"]["Kr"]["lines"]["L1M2"]["direct_eV"] += 1
    with pytest.raises(ValueError, match="references"):
        score.replay("new", data)


def test_mixed_space_rejected():
    case = compare.read(ba.HERE / "new.json")["cases"]["Ca"]
    case["v200"]["result"]["partial"]["11"]["counts"]["-1"] -= 1
    with pytest.raises(ValueError, match="virtual"):
        score.unseen("Ca", case)
    case["h160"]["result"]["M1"]["J2"] = 3
    with pytest.raises(ValueError, match="sector"):
        score.unseen("Ca", case)


@pytest.mark.xfail(
    strict=True,
    reason="New LM lines miss the simultaneous Direct MAE and interval gate",
)
def test_new_physical_goal():
    report = score.replay("new", compare.read(ba.HERE / "new.json"))
    assert report["numerical_pass"] and report["beats"]["NIST"]
