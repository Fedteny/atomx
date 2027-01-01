"""Check mixed-order Ce IV spectra and replay both against NIST records."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from atomx.methods import closed_core_gw as gw
from atomx.methods.dirac_fock import DFSolver
from docs.branch_physics import ce_balance as cb
from scripts.experimental_sources import ce_efg


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    d = json.loads(Path(cb.__file__).with_suffix(".json").read_bytes())
    db = tmp_path_factory.mktemp("balance") / "observations.sqlite"
    ce_efg.build(db)
    return d, db


def test_common_grid_and_root_representation(panel):
    d, _ = panel
    solver = cb.setup()
    old = DFSolver(
        Z=58,
        subshells=solver.subshells,
        ks=9,
        ns=120,
        nuclear="point",
        starting_potential="tfda",
    )
    assert sum(s.occupation for s in solver.subshells) == 54
    a, b = solver.bsp_data, old.bsp_data
    assert (b["ksp"], b["ksq"], b["nsp"], b["nsq"]) == (9, 9, 120, 120)
    assert d["ion"]["dimensions"] == dict(ns=120, nsp=119, nsq=120, ksp=8, ksq=9)
    for part in ("t", "gr", "grw", "tp"):
        assert (
            d["ion"]["mesh_sha256"][part]
            == hashlib.sha256(a[part].tobytes()).hexdigest()
        )
        if part != "tp":
            np.testing.assert_array_equal(a[part], b[part])
    np.testing.assert_array_equal(a["tp"], b["t"][1:-1])
    assert "KB=8/9" in d["ion"]["reference"]
    assert d["source"]["kinetic_balance"]
    for f in [Path(cb.__file__).resolve(), cb.BASE.resolve()]:
        assert d["source"]["sha256"][
            str(f.relative_to(cb.BASE.parents[2]))
        ] == cb.ce_structure.sha(f)


def test_signed_mixed_kernel_with_asymmetric_component_dimensions():
    data = cb.setup().bsp_data
    cache = gw.ConvolCache(data)
    rng = np.random.default_rng(91)

    def channel(n):
        blocks = []
        for key in ("nsp", "nsq"):
            u = rng.normal(size=(120, n + 1))
            u[0] = 0
            u[data[key] - 1 :] = 0
            blocks.append(u)
        return gw._Channels(
            tuple(u[:, 0] for u in blocks),
            tuple(range(n)),
            rng.normal(size=n),
            tuple(u[:, 1:] for u in blocks),
        )

    h, x = channel(3), channel(4)
    actual = cb.ce_gwfast._blocks(cache, 2, [h], [x])
    for a, b in zip(actual, [h, x], strict=True):
        np.testing.assert_allclose(a, gw._block(b, h, cache, 2), rtol=1e-11, atol=1e-11)


def test_independent_nist_lines_and_state_differences(panel):
    d, db = panel
    assert d["baseline"] == json.loads(cb.BASE.read_bytes())["ion"]
    assert d["delta"] == cb.compare(d["ion"], d["baseline"], db)
    for label in ("baseline", "ion"):
        row = d[label]
        assert (row["ns"], row["lmax"], row["cutoff_Ha"]) == (120, 20, 3200.0)
        assert row["max_moment_relative_error"] < 1e-10
        assert max(row["ph_dimensions"]) <= 2500
        assert sum(s["poles"] for s in row["states"]) == row["pole_slots"] <= 45_000_000
        e = np.array([s["energy_Ha"] for s in row["states"]])
        np.testing.assert_allclose(
            np.diff(e)[::2] * HARTREE_CM1, row["splittings_cm1"], atol=1e-8, rtol=0
        )
        for s in row["states"]:
            assert abs(s["residual_Ha"]) < 1e-10 and 0 < s["residue"] <= 1
            assert s["reference_Ha"] + s["shift_Ha"] == pytest.approx(
                s["energy_Ha"], abs=1e-11, rel=0
            )
        errors = []
        assert set(row["lines"]) == {"0-2", "0-3", "1-3"}
        for key, line in row["lines"].items():
            lo, hi = map(int, key.split("-"))
            theory = (e[hi] - e[lo]) * HARTREE_CM1
            observed = d["delta"]["lines"][key]["observed_cm1"]
            assert theory == pytest.approx(line["theory_cm1"], abs=1e-9, rel=0)
            assert theory - observed == pytest.approx(
                line["error_cm1"], abs=1e-8, rel=0
            )
            errors.append(abs(theory - observed))
        assert row["mae_cm1"] == pytest.approx(np.mean(errors), abs=1e-8, rel=0)
    for k, z in d["delta"]["lines"].items():
        i, j = map(int, k.split("-"))
        x = d["delta"]["states"]
        assert z["change_cm1"] == pytest.approx(
            (x[j]["energy_Ha"] - x[i]["energy_Ha"]) * HARTREE_CM1, abs=1e-9, rel=0
        )
    with pytest.raises(ValueError, match="cutoff"):
        cb.compare(d["ion"], dict(d["baseline"], lmax=19), db)
    with pytest.raises(ValueError, match="assignment"):
        cb.compare(
            d["ion"], dict(d["baseline"], states=d["baseline"]["states"][::-1]), db
        )


@pytest.mark.parametrize("key", ["0-2", "0-3", "1-3"])
def test_registered_one_percent_gate(panel, key):
    ion = panel[0]["ion"]
    assert ion["all_lines_within_one_percent"]
    assert abs(ion["lines"][key]["relative"]) < 0.01


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="mixed-order radial representation has not lowered the Ce IV line MAE",
)
def test_improved_gas_mae(panel):
    assert panel[0]["delta"]["mae_cm1"] < 0
