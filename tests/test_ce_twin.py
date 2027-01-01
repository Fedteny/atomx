"""Crossover must include ground states, all poles and the same optical model."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_twin as clock


def study():
    return json.loads((clock.ce_outer.HERE / "ce_twin.json").read_bytes())


def test_archived_abba():
    data = study()
    source = data["source"]
    assert source["radial_splines"] == 132
    assert len(source["affinity"]) == 6 and set(source["threads"].values()) == {"1"}
    assert source["inner"] == "aug-cc-pvtz"
    assert source["exterior"] == ["cc-pvdz", 32]
    prior = json.loads((clock.ce_outer.HERE / "ce_ionpanel.json").read_bytes())
    primary = next(r for r in prior["rows"] if r["index"] == 1)["variants"][0]
    assert not primary["independent_penalty"]
    rows = data["runs"]
    for key, value in clock.ratios(rows).items():
        assert data[key] == value
    for r in rows:
        g = r["ground"]
        assert g["host"]["nao"] == 429 and g["host"]["naux"] == 1606
        assert g["host"]["oxygen_count"] == 160
        assert g["host"]["dipole_residual"] < 1e-10
        assert (
            r["exterior"]["operator_sha256"] == primary["exterior"]["operator_sha256"]
        )
        assert r["outer_s"] < r["through_host_s"] <= r["through_join_s"] < r["wall_s"]
        assert r["ion"]["timing"]["wall_s"] <= r["through_join_s"]
        assert r["ion"]["workers"] == g["workers"] == 3
        assert r["ion"]["pole_slots"] == 46969542
        assert r["ion"]["mae_cm1"] == pytest.approx(119.87344, abs=1e-5)
        for name, n in (("host", 106), ("ghost", 26), ("gas", 26)):
            x = g[name]
            assert x["electrons"] == n and x["gradient_Ha"] < 1e-10
            assert x["basis_sha256"] == primary["ground"][name]["basis_sha256"]
            assert abs(x["energy_Ha"] - primary["ground"][name]["energy_Ha"]) < 1e-10
        if r["method"] == "pipeline":
            assert g["host"]["invariant_dimension"] == 120
            assert g["host"]["full_hcore_residual"] < 1e-9
            assert 0 <= g["wait_field_s"] <= r["outer_s"] + 1
        for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            np.testing.assert_allclose(
                r["bands"][k], primary["bands"][k], rtol=0, atol=tol
            )
        for k, v in r["error"].items():
            assert v < (1e-6 if k == "bands_cm1" else 1e-10)


def test_load_guard_includes_gas_and_each_pair():
    rows = study()["runs"]
    for r in rows:
        r["load"] = [0.0] * 3
        r["ion"]["timing"]["load"] = [0.0] * 2
        r["wall_s"] = 1 if r["method"] == "pipeline" else 11
    assert clock.ratios(rows)["tenfold"]
    rows[-1]["wall_s"] = 9.0
    assert not clock.ratios(rows)["tenfold"]
    rows[-1]["wall_s"] = 12.0
    rows[1]["ion"]["timing"]["load"][0] = 16
    result = clock.ratios(rows)
    assert not result["load_ok"] and not result["tenfold"]
    with pytest.raises(ValueError, match="unpaired"):
        clock.ratios(rows[1:])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Both fresh end-to-end speedups must reach 10x",
)
def test_tenfold():
    assert study()["tenfold"]


def test_source_and_model_cross_checks():
    from docs.branch_physics import ce_lowdin_checks

    d = ce_lowdin_checks.verify()
    assert d == json.loads((clock.ce_outer.HERE / "ce_lowdin_checks.json").read_bytes())
    offsets = d["efg_minus_film"]
    assert offsets["observed_cm1"][0] > 400
    assert np.all(np.abs(np.array(offsets["bands_cm1"])[:, 0]) < 3)
    assert all(
        max(abs(z) for z in v["tail_error_eV"]) < 0.01 for v in d["local"].values()
    )
    assert all(v["max_residual_Ha"] < 1e-12 for v in d["intermediate"].values())
