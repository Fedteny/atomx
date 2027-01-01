"""Check the independent wide scalar potential and frozen operator identities."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_anharmonic as anh
from docs.branch_physics import ce_wide as wide


def _archive():
    return json.loads(Path(wide.__file__).with_suffix(".json").read_bytes())


def test_wide_rejects_mixed_geometry_and_spacing():
    parent = json.loads(anh.tail.ARCHIVE.read_bytes())["results"]
    old = json.loads(wide.PRIOR.read_bytes())["results"]
    with pytest.raises(ValueError, match="geometry"):
        wide.wider(parent[0], parent[0]["points"], old[0])
    pts = [dict(q_bohr=x, constrained=False) for x in wide.OFFSETS]
    with pytest.raises(ValueError, match="geometry"):
        wide.wider(parent[1], pts, old[1])
    with pytest.raises(ValueError, match="geometry"):
        wide.wider(parent[0], pts, old[1])


@pytest.mark.parametrize("tag", [0, 1])
def test_wide_potential_and_branches(tag):
    parent = json.loads(anh.tail.ARCHIVE.read_bytes())["results"][tag]
    old = json.loads(wide.PRIOR.read_bytes())["results"][tag]
    data = _archive()
    w = data["results"][tag]
    assert w["constrained"] == parent["constrained"] == old["constrained"] == bool(tag)
    points = w["points"]
    assert tuple(p["q_bohr"] for p in points) == wide.OFFSETS
    for i, pt in enumerate(points):
        assert pt["index"] == i + 4 * tag and pt["constrained"] == bool(tag)
        g = pt["ground"]
        assert (g["electrons"], g["nao"], g["naux"]) == (106, 181, 1166)
        assert g["basis_sha256"] == parent["center"]["ground"]["basis_sha256"]
        assert g["gradient_Ha"] < 1e-8
        assert pt["polarization"]["oxygen_count"] == 162
        assert pt["polarization"]["dipole_residual"] < 1e-10
    # Independent five-point finite differences at the *original* external force.
    h = 0.03
    force = parent["physical"]["derivatives"][-1]["ground_slope_Ha_bohr"]
    e0 = parent["center"]["ground"]["energy_Ha"]
    a, b, c, d = [p["ground"]["energy_Ha"] - e0 for p in points]
    direct = [
        0.0,
        (a - b + 8 * (d - c)) / (12 * h) - force,
        (16 * (c + d) - (a + b)) / (24 * h * h),
        (b - a - 2 * (d - c)) / (12 * h**3),
        (a + b - 4 * (c + d)) / (24 * h**4),
    ]
    np.testing.assert_allclose(
        w["common_potential_Ha_per_bohr_power"], direct, atol=1e-11, rtol=0
    )
    assert w["coefficient4_amplification"] == pytest.approx(16 / (24 * 0.005**4) / 1296)
    # Check the spectrum without relabeling any archived electronic operator.
    replay = anh.solve(parent, direct, 0.6, 192)
    s = w["sticks"]
    for k, tol in anh.TOL.items():
        np.testing.assert_allclose(s[k][:12], replay[k][:12], atol=tol, rtol=0)
        change = np.max(abs(np.subtract(s[k][:12], old["sticks"][k][:12])))
        assert change == pytest.approx(w["wide_minus_narrow"]["first12_errors"][k])
    for key, field in (
        ("energy_eV", "first_shift_eV"),
        ("linear_dipole_f", "first_shift_f"),
    ):
        assert s[key][0] - old["sticks"][key][0] == pytest.approx(w[field])
    assert w["harmonic_check"]["passed"]
    assert w["local_converged"] and all(q["passed"] for q in w["grid_tests"])
    assert {(q["n"], q["L_bohr"]) for q in w["grid_tests"]} == {
        (128, 0.60),
        (192, 0.60),
        (256, 0.50),
        (256, 0.40),
    }
    if not tag:
        assert w["globally_single_well"]
    assert w["stability"]["low_curvature_floor_Ha_bohr2"] > 0
    ctrl = json.loads(anh.CTRL.read_bytes())
    held = anh.controls(data["results"], ctrl)
    for j in (2 * tag, 2 * tag + 1):
        np.testing.assert_allclose(
            held[j]["scf_minus_local_eV"],
            data["controls"][j]["scf_minus_local_eV"],
            atol=1e-12,
            rtol=0,
        )
        assert held[j]["passed"]


@pytest.mark.parametrize("tag", [0, 1])
@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="Wider and central stencils are not numerically interchangeable",
)
def test_same_first_twelve_sticks_across_stencils(tag):
    assert _archive()["results"][tag]["wide_minus_narrow"]["passed"]


@pytest.mark.xfail(
    raises=AssertionError, strict=True, reason="BVS quartic has a remote second well"
)
def test_wide_bvs_global_gate():
    assert _archive()["results"][1]["globally_single_well"]
