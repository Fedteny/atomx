"""Absolute vertical charge transfer and full multiplet controls."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_bright
from docs.branch_physics import ce_variational as cv
from scripts.experimental_sources import ce_efg, ce_mg


@pytest.fixture(scope="module")
def ct(tmp_path_factory):
    db = tmp_path_factory.mktemp("variational") / "facts.sqlite"
    ce_efg.build(db)
    d = json.loads(Path(cv.__file__).with_suffix(".json").read_bytes())
    obs = ce_mg.read(db)["ct"]
    assert obs == d["observation"]
    assert d["onset_eV"] == pytest.approx(
        1e7 / obs["nm"] * HARTREE_EV / HARTREE_CM1, abs=1e-14, rel=0
    )
    assert len(d["results"]) == len(cv.CASES)
    return d


def test_isolated_branch_and_ground(ct):
    parent = json.loads(
        Path(cv.ce_mg.__file__).with_name("ce_mg_results.json").read_bytes()
    )
    for row, case in zip(ct["results"], cv.CASES, strict=True):
        site, bvs, basis = case
        assert tuple(row["case"]) == case
        env = row["environment"]
        assert env["case"] == site and env["defect_charge"] == 0
        assert env["stationary"]["electrons"] == 106
        assert env["constraint"] == ("bond-valence sums" if bvs else "none")
        assert env["oxygen_basis"] == basis
        assert env["max_tangent_force_eV_A" if bvs else "max_force_eV_A"] < 0.01
        assert len(env["Mg_O_A"]) == (6 if site == "octahedral" else 4)
        r = row["response"]
        assert (
            r["count"]
            == r["n_roots"]
            == sum(x["multiplicity"] for x in r["lines"])
            == 96
        )
        assert r["cutoff_Ha"] > r["lines"][-1]["energy_Ha"] + ce_bright._DEGENERACY_HA
        assert r["residual_Ha"] < 1e-8 and r["metric_error"] < 1e-10
        assert r["n_ph"] == (6784 if basis == "def2-svp" else 13992)
        assert r["iterations"][-1][0] < r["n_ph"] and r["iterations"][-1][1] < 1e-10
        assert sum(x["oscillator_strength"] for x in r["lines"]) == pytest.approx(
            r["low_mode_f"], abs=1e-11, rel=0
        )
        assert 0 < r["ct_strength"] <= r["low_mode_f"] <= r["all_mode_f"]
        first = next(
            x
            for x in r["lines"]
            if x["oxygen_p_to_4f"] >= 0.5 and x["oscillator_strength"] > 1e-10
        )
        assert (
            first["first_root"] == r["first_bright_ct"]["first_root"]
            and first["multiplicity"] == 1
        )
        if not bvs:
            prev = parent["results"][site]["response"]
            old = prev["tdhf"]["first_bright_ct"]
            assert old["first_root"] == first["first_root"]
            assert abs(old["energy_eV"] - first["energy_eV"]) < 1e-8
            assert (
                abs(
                    row["frozen3"]["relaxed_eV"]
                    - prev["state_specific"]["three"]["relaxed_eV"]
                )
                < 1e-8
            )


def test_all_ordered_multiplets_reproduced(ct):
    for row in ct["results"][:4]:
        a, b = row["response"], row["dense"]
        for key, tol in (
            ("energy_eV", 1e-8),
            ("f_tensor", 1e-9),
            ("oxygen_p_to_4f", 1e-7),
            ("oscillator_strength", 1e-10),
        ):
            x, y = [np.array([r[key] for r in d["lines"]]) for d in (a, b)]
            assert np.max(abs(x - y)) == row["delta"][key] < tol
        assert row["delta"]["density"] < 1e-8
        assert row["delta"]["total_f"] < 1e-9


def test_same_start_and_both_gradients(ct):
    for r in ct["results"]:
        if "frozen3" in r:
            assert abs(r["frozen3"]["initial_Ha"] - r["joint3"]["initial_Ha"]) < 1e-10
            assert r["frozen3"]["relaxed_eV"] > r["joint3"]["relaxed_eV"]
        assert r["environment"]["wall_s"] < r["ground_to_joint3_s"] < r["wall_s"]
        for name in ("joint2", "joint3"):
            x = r[name]
            assert x["min_fidelity"] > 0.5 and x["initial_final_overlap"] ** 2 > 0.5
            assert x["ground_exclusion"] < 1e-9 and x["metric_residual"] < 1e-9
            assert x["gradient_Ha"] < 1e-8 and x["coefficient_gradient_Ha"] < 1e-9
            assert x["configurations"] == 1 + 52 * (x["pairs"] - 1)
            assert 0 < x["relaxed_Ha"] <= x["initial_Ha"]
            assert r["minus_onset_eV"][name] == x["relaxed_eV"] - ct["onset_eV"]
            mu = np.array(x["transition_dipole_au"])
            assert x["oscillator_strength"] == pytest.approx(
                (2 / 3) * x["relaxed_Ha"] * (mu @ mu), abs=1e-14, rel=0
            )
