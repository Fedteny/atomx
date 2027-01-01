"""Verify the ABBA boundary, residuals and both independent timing pairs."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_outer_clock as clock


def study():
    return json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "docs/branch_physics/ce_outer_clock.json"
        ).read_bytes()
    )


def test_fresh_abba():
    d = study()
    rows = d["runs"]
    assert len(d["source"]["affinity"]) == 6
    assert d["source"]["radial_splines"] == 132
    assert d["source"]["exterior"] == ["cc-pvdz", 32]
    assert d["source"]["inner"] == "aug-cc-pvtz"
    for k, v in clock.ratios(rows).items():
        assert d[k] == v
    for row in rows:
        assert row["error"]["bands_cm1"] < 1e-6
        assert max(e for k, e in row["error"].items() if k != "bands_cm1") < 1e-10
        assert row["through_host_s"] <= row["through_join_s"] < row["wall_s"]
        assert row["ion"]["timing"]["wall_s"] <= row["through_join_s"]
        assert row["ion"]["workers"] == 3
        assert (row["ground"]["host"]["nao"], row["ground"]["host"]["naux"]) == (
            429,
            1606,
        )
        assert row["ground"]["host"]["dipole_residual"] < 1e-10
        assert (
            row["ground"]["transform_s"]
            < row["ground"]["wall_s"]
            < row["through_host_s"]
        )
        for k in ("host", "ghost", "gas"):
            r = row["ground"][k]
            assert r["cycles"] == rows[0]["ground"][k]["cycles"]
            assert r["gradient_Ha"] < 1e-10
            assert r["basis_sha256"] == rows[0]["ground"][k]["basis_sha256"]
        for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            np.testing.assert_allclose(
                row["bands"][k], rows[0]["bands"][k], rtol=0, atol=tol
            )
    assert not d["tenfold"] or all(max(r["ion"]["timing"]["load"]) < 16 for r in rows)


def test_earlier_load_failures_are_retained():
    final = study()
    base = Path(__file__).resolve().parents[1] / "docs/branch_physics"
    for run in ("load", "repeat"):
        older = json.loads((base / f"ce_outer_clock_{run}.json").read_bytes())
        assert older["source"] == final["source"]
        assert not older["load_ok"]
        assert not clock.ratios(older["runs"])["tenfold"]
        for a, b in zip(older["runs"], final["runs"], strict=True):
            for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
                np.testing.assert_allclose(
                    a["bands"][k], b["bands"][k], rtol=0, atol=tol
                )
    report = json.loads((base / "ce_outer_checks.json").read_bytes())
    load = [
        v for row in final["runs"] for v in row["load"] + row["ion"]["timing"]["load"]
    ]
    assert report["load_range"] == [min(load), max(load)]
    assert report["load_ok"] == (max(load) < 16)


def test_both_pairs_required():
    rows = study()["runs"]
    for r in rows:
        r["load"] = [0] * 3
        r["wall_s"] = 1.0 if r["method"] == "block" else 12.0
    assert clock.ratios(rows)["tenfold"]
    rows[0]["load"][1] = 16
    assert not clock.ratios(rows)["tenfold"]
    rows[0]["load"][1] = 0
    rows[-1]["wall_s"] = 9
    assert not clock.ratios(rows)["tenfold"]
    with pytest.raises(ValueError, match="unpaired"):
        clock.ratios(rows[1:])
    rows[1]["wall_s"] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        clock.ratios(rows)


@pytest.mark.xfail(
    strict=True,
    reason="Two controlled tenfold wins on the full diffuse model remain open",
)
def test_tenfold_target():
    assert study()["tenfold"]
