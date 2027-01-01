"""Wall-clock evidence belongs to its actual six-attachment Hamiltonian."""

import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from docs.branch_physics import ce_throughput as clock

FILE = Path(clock.__file__).with_suffix(".json")


@pytest.mark.parametrize("f", [FILE.with_stem("ce_throughput_busy"), FILE])
def test_crossovers(f):
    d = json.loads(f.read_bytes())
    trials = d["runs"]
    assert d["load_ok"] == (max(max(r["load"]) for r in trials) < 16)
    assert tuple(r["method"] for r in trials) == clock.ORDER
    baseline = trials[0]
    for r in trials:
        src = r["source"]
        assert src["oxygen_basis"] == "def2-tzvp"
        assert src["ns"] == r["ion"]["ns"] == 120
        assert src["affinity"] == baseline["source"]["affinity"]
        assert len(src["affinity"]) == 2 and set(src["threads"].values()) == {"1"}
        assert r["ion"]["pole_slots"] == 39349079
        assert r["ground"]["cluster"]["nao"] == 309
        assert r["ion"]["timing"]["wall_s"] <= r["through_projection_s"]
        assert 0 < r["host_s"] <= r["through_projection_s"] < r["wall_s"]
        # Recompute saved scalar differences. The full AO arrays are transient.
        err = r["error"]
        for k in ("dm", "gas_dm", "hcore", "field", "reference_Ha", "states_Ha"):
            assert 0 <= err[k] < 1e-10
        assert err["gw"] == clock.ce_speed.check_ion(r["ion"], baseline["ion"])
        for k, tol in (
            ("bands_cm1", 1e-6),
            ("oscillator_strength", 1e-10),
            ("relaxed_cm1", 1e-6),
        ):
            x, y = [
                pred[k] if k == "relaxed_cm1" else pred["mean_field"][k]
                for pred in (r, baseline)
            ]
            assert err[k] == np.max(np.abs(np.subtract(x, y))) < tol
        for k in ("gas", "cluster"):
            assert r["ground"][k]["gradient_Ha"] < 1e-9
            for pair, ref in zip(
                r["relaxation"][k], baseline["relaxation"][k], strict=True
            ):
                assert pair["cycles"] == ref["cycles"]
                assert pair["gradient_Ha"] < 1e-7 and pair["exclusion"] < 1e-9
                assert abs(pair["gap_Ha"] - ref["gap_Ha"]) < 1e-10
        assert all(len(r["relaxation"][k]) == 3 for k in ("gas", "cluster"))
        assert (
            r["ground"]["cluster"]["basis_sha256"]
            == baseline["ground"]["cluster"]["basis_sha256"]
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="tenfold high-resolution total wall time not established",
)
def test_end_to_end():
    d = json.loads(FILE.read_bytes())
    a, b = [
        median(r["wall_s"] for r in d["runs"] if r["method"] == method)
        for method in ("serial", "tile")
    ]
    assert d["load_ok"] and a / b >= 10
