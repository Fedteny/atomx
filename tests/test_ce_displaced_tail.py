"""Check extrapolation on identical stationary electronic branches and common force."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_displaced_tail as tail
from docs.branch_physics import ce_displaced_vib


def test_extrapolation_distinguishes_force_from_gap_and_keeps_mixing():
    q = 0.2
    case = dict(
        vertical_eV=(HARTREE_EV * np.array([0.2, 0.3])).tolist(),
        center=dict(ground=dict(energy_Ha=-10.0)),
        physical=dict(
            derivatives=[
                dict(
                    slope_Ha_bohr=[[0.05, 0.1], [0.1, -0.1]],
                    hessian_Ha_bohr2=[[0.25, -0.1], [-0.1, 0.2]],
                    ground_slope_Ha_bohr=-0.4,
                    ground_curvature_Ha_bohr2=1.0,
                )
            ]
        ),
    )
    h11, h22, h12 = 0.215, 0.284, 0.018
    mid = 0.5 * (h11 + h22)
    split = np.hypot(0.5 * (h11 - h22), h12)
    adiabatic = np.array([mid - split, mid + split])
    e0 = -10.0 - 0.4 * q + 0.5 * q * q
    good = tail.compare(case, q, e0, adiabatic)
    assert good["passed"]
    np.testing.assert_allclose(good["scf_minus_quadratic_eV"], 0, atol=1e-12, rtol=0)
    # The total excited potential can look correct through cancellation.
    shift = 2 * tail.TOL_EV / HARTREE_EV
    bad = tail.compare(case, q, e0 + shift, adiabatic - shift)
    assert not bad["passed"]
    np.testing.assert_allclose(
        bad["scf_minus_quadratic_eV"],
        2 * tail.TOL_EV * np.array([1, -1, -1, 0, 0]),
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ArithmeticError, match="invalid"):
        tail.compare(case, q, np.nan, adiabatic)


def test_failure_preserves_geometry(monkeypatch):
    def fail(folder, idx):
        raise ArithmeticError("lost stationary solution")

    monkeypatch.setattr(tail, "_point", fail)
    assert tail._trial(None, 3) == dict(
        index=3, constrained=True, q_bohr=0.12, failure="lost stationary solution"
    )


def _archive():
    return json.loads(Path(tail.__file__).with_suffix(".json").read_bytes())


def test_tail_observables_replay():
    d = _archive()
    parent = json.loads(tail.ARCHIVE.read_bytes())
    assert d["tolerance_eV"] == tail.TOL_EV
    assert len(d["results"]) == 4
    assert len(d["differences"]) == 2
    for i, a in enumerate(d["results"]):
        tag, slot = divmod(i, 2)
        assert a["index"] == i
        assert a["constrained"] == bool(tag)
        assert a["q_bohr"] == tail.POINTS[slot]
        assert "failure" not in a
        c = parent["results"][tag]
        g = a["ground"]
        assert (g["electrons"], g["nao"], g["naux"]) == (106, 181, 1166)
        assert g["basis_sha256"] == c["center"]["ground"]["basis_sha256"]
        assert g["gradient_Ha"] < 1e-8
        assert a["polarization"]["oxygen_count"] == 162
        assert a["core_boundary_Ha"][0] < -16 < a["core_boundary_Ha"][1]
        assert min(a["frame_min_cos2"]) > 0.5
        assert [x["anchored"] for x in a["endpoints"]] == [True, False]
        for x in a["endpoints"]:
            assert max(x["orbital_Ha"], x["particle_Ha"]) < 5e-10
            assert x["coefficient_Ha"] < 5e-11
            assert x["min_seed_overlap"] ** 2 > 0.5
            assert x["core_hole_norm"] < 2e-4
            assert x["relaxation_eV"] < 0
        e, _, mu = ce_displaced_vib.diagonalize(
            *(np.array(a[key]) for key in ("metric", "ensemble_Ha", "mu_au"))
        )
        np.testing.assert_allclose(
            a["adiabatic_f"], 2 / 3 * e * np.sum(mu**2, axis=1), atol=1e-12, rtol=0
        )
        replay = tail.compare(c, a["q_bohr"], g["energy_Ha"], e)
        assert replay["passed"] == a["comparison"]["passed"]
        for name in ("scf_eV", "quadratic_eV", "scf_minus_quadratic_eV"):
            np.testing.assert_allclose(
                replay[name], a["comparison"][name], atol=1e-12, rtol=0
            )
    for i, item in enumerate(d["differences"]):
        delta = [
            d["results"][j]["comparison"]["scf_minus_quadratic_eV"][3]
            for j in (i, i + 2)
        ]
        assert item["q_bohr"] == tail.POINTS[i]
        assert item["low_potential_error_bvs_minus_original_eV"] == pytest.approx(
            delta[1] - delta[0]
        )
        assert item["passed"] == (abs(delta[1] - delta[0]) < tail.TOL_EV)


def test_direct_anderson_failure_archive():
    """All free endpoints failed before any orbital-frame restarts."""
    old = json.loads(
        Path(tail.__file__).with_name("ce_displaced_tail_failed.json").read_bytes()
    )
    history = old["historical_execution"]
    assert not old["passed"] and not old["differences"]
    assert history["stages"] == [
        "ce_displaced._stationary(env, seed, True)",
        "ce_displaced._stationary(env, seed, False)",
    ]
    assert (
        history["moving_frame_restarts"] == history["lbfgsb_preoptimization_calls"] == 0
    )
    assert (history["max_steps"], history["anderson_history"]) == (240, 48)
    assert history["orbital_and_particle_tolerance_Ha"] == 5e-10
    assert history["coefficient_tolerance_Ha"] == 5e-11
    assert history["failure_fields_Ha"] == ["orbital", "particle", "coefficient"]
    assert history["failure_stage"] == "free endpoint"
    hashes = old["historical_source"]["historical_sha256"]
    assert (
        hashes[history["driver"]]
        == "495187eff38dd8715c4e6bf1ccb8fc2a4d1431b9a6b508e9a9014505e1565a40"
    )
    assert (
        hashes["docs/branch_physics/ce_displaced.py"]
        == json.loads(tail.ARCHIVE.read_bytes())["source"]["sha256"][
            "docs/branch_physics/ce_displaced.py"
        ]
    )
    assert len(old["results"]) == 4
    for item, row in zip(history["queue"], old["results"], strict=True):
        assert item == {k: row[k] for k in ("index", "constrained", "q_bohr")}
        assert row["ground_setup_s"] > 0
        assert 0 < row["anchor"]["steps"] <= 240 and row["anchor"]["relaxation_eV"] < 0
        failure = row["failure"]
        assert failure.startswith("unconverged displaced singlet ")
        values = np.array(failure.split()[-3:], dtype=float)
        assert np.isfinite(values).all()
        assert np.any(values >= np.array([5e-10, 5e-10, 5e-11]))
