"""Same six attachments and all GW modes in each fresh-process crossover."""

import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from docs.branch_physics import ce_parallel as bench

BASE = Path(bench.__file__).with_suffix(".json")


@pytest.mark.parametrize("path", [BASE, BASE.with_stem("ce_parallel_load")])
def test_fresh_sources_and_full_observables(path):
    study = json.loads(path.read_bytes())
    results = study["runs"]
    assert len(results) == len(bench.FILES)
    baseline = results[0]
    assert study["load_ok"] == (
        max(max(x["load"] + x["ion"]["timing"]["load"]) for x in results) < 16
    )
    for i, row in enumerate(results):
        method, cpus = bench.setting(i)
        s = row["source"]
        assert method == row["method"]
        assert s["oxygen_basis"] == "def2-tzvp"
        assert s["affinity"] == baseline["source"]["affinity"][:cpus]
        assert set(s["threads"].values()) == {"1"}
        assert row["ion"]["ns"] == s["ns"] == 120
        assert row["ion"]["pole_slots"] == 39349079
        if method == "parallel":
            r = row["ion"]
            assert r["workers"] == s["workers"] == cpus - 1
            assert len(r["ranks"]) == len(r["ph_dimensions"]) == 23
            assert sorted((v["rank"], v["n_ph"]) for v in r["ranks"]) == list(
                enumerate(r["ph_dimensions"])
            )
            assert r["max_moment_relative_error"] < 1e-10
        assert row["ground"]["cluster"]["nao"] == 309
        assert row["ion"]["timing"]["wall_s"] <= row["through_projection_s"]
        assert 0 < row["host_s"] <= row["through_projection_s"] < row["wall_s"]
        assert row["cpu_s"] > 0
        assert all(len(row["relaxation"][k]) == 3 for k in ("gas", "cluster"))
        error = row["error"]
        assert error["gw"] == bench.ce_speed.check_ion(row["ion"], baseline["ion"])
        for k in ("dm", "gas_dm", "hcore", "field", "reference_Ha", "states_Ha"):
            assert 0 <= error[k] < 1e-10
        for k, tol in (
            ("bands_cm1", 1e-6),
            ("oscillator_strength", 1e-10),
            ("relaxed_cm1", 1e-6),
        ):
            a, b = [
                d[k] if k == "relaxed_cm1" else d["mean_field"][k]
                for d in (row, baseline)
            ]
            assert error[k] == np.max(np.abs(np.subtract(a, b))) < tol
        for k in ("gas", "cluster"):
            assert row["ground"][k]["gradient_Ha"] < 1e-9
            for p, q in zip(
                row["relaxation"][k], baseline["relaxation"][k], strict=True
            ):
                assert p["cycles"] == q["cycles"]
                assert p["gradient_Ha"] < 1e-7 and p["exclusion"] < 1e-9
                assert abs(p["gap_Ha"] - q["gap_Ha"]) < 1e-10


def speed(path):
    study = json.loads(path.read_bytes())
    assert study["load_ok"]
    a, b = [
        median(row["wall_s"] for row in study["runs"][:4] if row["method"] == m)
        for m in ("serial", "parallel")
    ]
    return a / b


def test_total_wall():
    assert speed(BASE) >= 10


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="shared-host six-CPU total time misses tenfold",
)
def test_total_with_other_basis_jobs():
    assert speed(BASE.with_stem("ce_parallel_load")) >= 10
