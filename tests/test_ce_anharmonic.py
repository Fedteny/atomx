"""Independent checks on the local oscillator, preparation and outer controls."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_anharmonic as anh


def _parent():
    return json.loads(anh.tail.ARCHIVE.read_bytes())


def _archive():
    return json.loads(Path(anh.__file__).with_suffix(".json").read_bytes())


def test_five_point_ground_potential_and_balancing_force():
    case = copy.deepcopy(_parent()["results"][0])
    exact = np.polynomial.Polynomial([0.12, -0.2, 0.6, -0.9, 0.21])
    case["center"]["ground"]["energy_Ha"] = exact(0.0)
    for row in case["points"]:
        row["ground"]["energy_Ha"] = exact(row["q_bohr"])
    force = case["physical"]["derivatives"][-1]["ground_slope_Ha_bohr"]
    np.testing.assert_allclose(
        anh.coefficients(case), [0.0, -0.2 - force, 0.6, -0.9, 0.21], atol=5e-8, rtol=0
    )
    case["points"][0]["q_bohr"] = 0.1
    with pytest.raises(ValueError, match="stencil"):
        anh.coefficients(case)


def test_same_potential_has_no_condon_sidebands_and_no_zpe_shift():
    case = _parent()["results"][0]
    d = case["physical"]["derivatives"][-1]
    d["slope_Ha_bohr"] = d["hessian_Ha_bohr2"] = np.zeros((2, 2))
    d["dipole_derivative"] = np.zeros((2, 3))
    s = anh.solve(case, [0.0, 0.0, 1.0, -0.8, 0.3], 0.5, 128)
    assert s["ground_mean_bohr"] > 0
    active = np.flatnonzero(np.asarray(s["linear_dipole_f"]) > 1e-12)
    assert len(active) == 2
    e = np.asarray(case["vertical_eV"])
    ref = 2 / 3 * e / HARTREE_EV * np.sum(np.square(case["dipole_au"]), axis=1)
    np.testing.assert_allclose(np.array(s["energy_eV"])[active], e, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        np.array(s["linear_dipole_f"])[active], ref, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(s["interference_f"], 0, atol=1e-13, rtol=0)


def test_coordinate_reversal_preserves_coherent_strength_and_spectrum():
    case = _parent()["results"][0]
    c = anh.coefficients(case)
    s = anh.solve(case, c, 0.5, 128)
    d = case["physical"]["derivatives"][-1]
    for key in ("slope_Ha_bohr", "dipole_derivative"):
        d[key] = -np.asarray(d[key])
    inverted = anh.solve(case, c * (-1) ** np.arange(5), 0.5, 128)
    assert s["first_mean_bohr"] == pytest.approx(
        -inverted["first_mean_bohr"], abs=1e-11
    )
    for key in ("energy_eV", "linear_dipole_f", "interference_f"):
        np.testing.assert_allclose(s[key][:12], inverted[key][:12], atol=1e-10, rtol=0)
    assert max(abs(np.array(s["interference_f"]))) > 1e-8
    with pytest.raises(ArithmeticError, match="convexity"):
        anh.stability(case, [0.0, 0.0, 1.0, -4.0, -2.0], 0.6)


@pytest.mark.parametrize("tag", [0, 1])
def test_held_out_potentials_and_local_spectrum(tag):
    ctrl = json.loads(anh.CTRL.read_bytes())
    record = _archive()
    case = _parent()["results"][tag]
    row = record["results"][tag]
    c = np.asarray(row["common_potential_Ha_per_bohr_power"])
    np.testing.assert_allclose(c, anh.coefficients(case), atol=1e-12, rtol=0)
    assert row["stability"]["low_curvature_floor_Ha_bohr2"] > 0
    assert 0.0 < row["stability"]["low_min_bohr"] < 0.15
    assert row["harmonic_check"]["passed"]
    assert all(test["passed"] for test in row["grid_tests"] if test["L_bohr"] >= 0.5)
    replay = anh.solve(case, c, 0.5, 192)
    s = row["sticks"]
    for key, tol in anh.TOL.items():
        np.testing.assert_allclose(replay[key][:12], s[key][:12], atol=tol, rtol=0)
    assert sum(s["linear_dipole_f"]) == pytest.approx(
        s["linear_dipole_sum_f"], abs=1e-10
    )
    assert s["dipole_closure_au2"] < 1e-10
    for i in (2 * tag, 2 * tag + 1):
        point = ctrl["results"][i]
        archived = record["controls"][i]
        assert point["q_bohr"] == archived["q_bohr"]
        q = point["q_bohr"]
        ground = np.polynomial.Polynomial(c)(q) * HARTREE_EV
        _, h = anh.tail.predict(case, q)
        gap = np.linalg.eigvalsh(h) * HARTREE_EV
        delta = point["comparison"]["scf_eV"] - np.r_[ground, gap, ground + gap]
        np.testing.assert_allclose(
            delta, archived["scf_minus_local_eV"], atol=1e-10, rtol=0
        )
        assert archived["passed"] and max(abs(delta)) < ctrl["tolerance_eV"]


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="Four quadratic tail potentials fail 10 meV",
)
def test_original_quadratic_tail_gate():
    assert json.loads(anh.CTRL.read_bytes())["passed"]


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="Narrowest wall affects the twelfth lowest level",
)
def test_all_three_walls_gate():
    assert _archive()["results"][0]["local_converged"]


@pytest.mark.parametrize("tag", [0, 1])
@pytest.mark.xfail(
    raises=AssertionError, strict=True, reason="Far spurious well or unbounded quartic"
)
def test_global_single_well_gate(tag):
    assert _archive()["results"][tag]["globally_single_well"]
