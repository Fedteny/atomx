"""Subthreshold and joint experimental checks for dynamical spectra."""

import numpy as np
import pytest

from atomx.methods.dyson_spinor import Block, Response


def test_seed_above_threshold_recovers_subthreshold_pole():
    # H=[[2,.5],[.5,1]]; the static seed 1.75 is outside the interval.
    one = np.ones(1)
    a = 2 * np.eye(1)
    b = np.zeros_like(a)
    mode = Response(a, b, one, (((0,), Block(one, np.array([[0.5]]))),))
    assert mode.lowest(1).omega[0] == pytest.approx(1.5 - np.sqrt(0.5), abs=1e-10)
    uncoupled = Response(a, b, one, (((0,), Block(one, b)),))
    with pytest.raises(ValueError, match="subthreshold"):
        uncoupled.lowest(1)
    with pytest.raises(ValueError, match="sector"):
        Response(a, b, one, (((0.0,), Block(one, b)),))


@pytest.fixture(scope="module")
def result():
    from docs.gw_dyson import score

    rows = score.scores()
    import json

    assert rows == json.loads((score.HERE / "score.json").read_bytes())
    return rows


def test_matched_energy_and_strength_gates(result):
    from docs.gw_dyson import observations as obs

    table = result["table"]
    assert len(table) == 20 and sum(bool(r["error_f"]) for r in table) == 18
    assert sum(bool(r["uncertainty_eV"]) for r in table) == 8
    metrics = result["metrics"]
    for name in ("mae_eV", "mae_f"):
        assert metrics["pair"][name] < min(
            metrics[m][name] for m in ("tdhf", "bse", "separate", "coherent")
        )
    assert metrics["pair"]["wins_vs_bse"] == 17
    assert metrics["pair"]["wins_f_vs_bse"] == 13
    for k in ("pair", "separate", "coherent"):
        assert max(x["energy_eV"] for x in result["drifts"][k].values()) < 0.01
        assert max(x["f"] for x in result["drifts"][k].values()) < 0.001
    he = result["helium"]
    for i in range(2):
        f = obs.HE_F[i + 2]
        x = table[i]["values"]["pair"]
        assert abs(x["f"] - f.value) < f.uncertainty
        assert abs(x["projected_f"] - f.value) > f.uncertainty
        assert 0 < x["weight"] < 1 and x["cross"] > 0
    for k in ("bse", "coherent"):
        assert abs(he["pair"]["fsum"] - 2) < abs(he[k]["fsum"] - 2)
        assert abs(he["pair"]["error_alpha"]) < abs(he[k]["error_alpha"])


def test_residue_and_causality_audit():
    from docs.gw_dyson import score

    for row in score.load(score.atomic)["cases"]:
        pole = row["charged"]
        assert 0 < pole["overlap"] <= pole["weight"] <= 1
        assert max(pole["residual"], pole["ward"]) < 1e-7
        for key in ("coherent", "separate"):
            t = row[key]
            assert max(t["residual"]) < 1e-7 and min(t["strength"]) >= 0
            assert sum(t["strength"]) < t["fsum"]
    for row in score.load(score.pair)["cases"]:
        assert 0 < row["removal_weight"] < 1
        assert 0 < min(row["primary_weight"]) <= max(row["primary_weight"]) <= 1
        assert max(row["residual"], row["ground_residual"]) < 1e-7
        assert min(row["strength"]) >= 0 and sum(row["strength"]) < row["fsum"]
        if row["mesh"] == [2, 5, 14]:
            assert len(row["audit"]) == 4 and np.max(row["audit"]) < 1e-7


def test_helium_diffuse_orbitals_resolve_bound_states(result):
    from docs.gw_dyson import observations as obs

    pairs = [t for t in result["rydberg"] if t["lmax"] == 5 and t["radial"] == 14]
    a, b = [t["candidates"] for t in pairs]
    assert not a[3]["bound"] and "error_eV" not in a[3]
    assert all(x["bound"] for x in b)
    for i in (0, 1):
        assert abs(a[i]["energy_eV"] - b[i]["energy_eV"]) < 0.01
        assert abs(a[i]["f"] - b[i]["f"]) < 0.001
    for i in (2, 3):
        assert abs(b[i]["error_f"]) < obs.HE_F_HIGH[i + 2].uncertainty
        assert abs(b[i]["error_eV"]) < abs(
            a[i]["energy_eV"] - obs.HE_E_HIGH[i + 2].value
        )


@pytest.mark.xfail(
    strict=True,
    reason="A charge-conserving vertex alone does not restore the measured He intensity",
)
def test_one_boson_absolute_strength(result):
    from docs.gw_dyson import observations as obs

    assert abs(result["helium"]["coherent"]["error_f"][0]) <= obs.HE_F[2].uncertainty


@pytest.mark.xfail(
    strict=True, reason="Contracted Dirac–Coulomb alpha is outside the PTB interval"
)
def test_static_helium_response(result):
    from docs.gw_dyson import observations as obs

    assert abs(result["helium"]["pair"]["error_alpha"]) <= obs.HE_ALPHA.uncertainty


@pytest.mark.xfail(
    strict=True, reason="Dirac–Coulomb Ar w line remains above experiment"
)
def test_argon_w(result):
    row = next(t for t in result["table"] if (t["z"], t["n"]) == (18, 2))
    assert abs(row["error_eV"]["pair"]) <= row["uncertainty_eV"]
