"""Independent KL import mask and matched-space numerical controls."""

from copy import deepcopy

import pytest

from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.non_xas import xes


@pytest.fixture(scope="module")
def data():
    return compare.read(run.HERE / "hold.json")


def test_expanded_panel(data):
    report = hold.replay(data)
    assert set(run.NEW) == {"Sr", "Pd", "Cd", "Xe", "Ba"}
    assert len(data["controls"]) == 6
    assert report["numerical_pass"]
    assert all(
        v["max_Ha"] < 1e-8 and v["max_eV"] < 1e-6
        for v in data["control_drift"].values()
    )
    new = report["panels"]["new"]
    assert new["direct_eV"].keys() == run.NEW.keys()
    p = report["panels"]["combined"]
    assert len(p["direct_eV"]) == 10 and "Ne" not in p["direct_eV"]
    assert p["metrics"]["NIST"]["mae_eV"] == pytest.approx(0.3405)
    assert p["metrics"]["unclipped"]["mae_eV"] == pytest.approx(0.626695, abs=1e-6)
    assert all(
        d[k] < 0 for d in new["errors_eV"]["unclipped"].values() for k in xes.LINES
    )
    assert new["sensitivity"]["independent_direct_range_eV"][0] > 0
    assert (
        p["metrics"]["unclipped"]["split_mae_eV"] < p["metrics"]["NIST"]["split_mae_eV"]
    )


def test_mask_never_uses_blended_or_missing_lines(data):
    refs = compare.read(run.HERE / "nist.json")
    refs["Sr"]["lines"]["KL2"]["blend"] = "KL2,3"
    with pytest.raises(ValueError, match="blended"):
        hold.check_refs(refs)
    with pytest.raises(ValueError, match="incomplete"):
        hold.summarize({k: v for k, v in data["cases"].items() if k != "Ba"}, refs)


def test_references_cannot_change_photons(data):
    refs = compare.read(run.HERE / "nist.json")
    refs["Cd"]["lines"]["KL2"]["direct_eV"] += 10.0
    refs["Sr"]["lines"]["KL3"]["theory_eV"] -= 10.0
    changed = hold.summarize(data["cases"], refs)
    assert changed["predictions"] == data["report"]["predictions"]
    assert (
        changed["panels"]["new"]["metrics"]
        != data["report"]["panels"]["new"]["metrics"]
    )


@pytest.mark.parametrize(
    "change", ["frequency", "occupation", "virtual", "angular", "nucleus", "stale"]
)
def test_rejects_wrong_physics_and_stale_source(data, change):
    d = deepcopy(data)
    h = d["cases"]["Ba"]["h120"]["K"]
    if change == "frequency":
        h["delta_Ha"]["freq"] *= 2
    elif change == "occupation":
        h["occupation"]["1s1/2"] = 2
    elif change == "virtual":
        d["cases"]["Ba"]["v200"]["partial"]["11"]["counts"].pop("-12")
    elif change == "angular":
        h["J2"] = 3
    elif change == "nucleus":
        h["nucleus"]["requested_mass_number"] = 136
    else:
        d["sources"].clear()
    with pytest.raises(ValueError, match="vacancy|virtual|state|stale"):
        hold.replay(d)


def test_large_grid_effect_stays_in_panel(data):
    c = deepcopy(data["cases"])
    c["Sr"]["h160"]["K"]["terms_Ha"]["DF"] += 0.01
    modified = hold.summarize(c, compare.read(run.HERE / "nist.json"))
    assert not modified["numerical_pass"] and not modified["beats_NIST"]
    assert modified["panels"] == data["report"]["panels"]


def test_explicit_kl_input_limits():
    with pytest.raises(ValueError):
        run.kl.neutral(*run.NEW["Ba"], 100)
    with pytest.raises(ValueError):
        run.kl.vacancy(*run.NEW["Sr"], "L1")
    with pytest.raises(ValueError):
        run.kl.neutral(57, 139, run.NEW["Ba"][2] + " 5d1")
    with pytest.raises(ValueError):
        run.kl.vacancy(46, 106, run.NEW["Sr"][2], "K")


@pytest.mark.xfail(
    strict=True, reason="Absolute errors on the ten new Direct lines exceed NIST Theory"
)
def test_independent_absolute_target(data):
    m = data["report"]["panels"]["new"]["metrics"]
    assert m["unclipped"]["mae_eV"] < m["NIST"]["mae_eV"]
