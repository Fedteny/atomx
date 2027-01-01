"""Quadratic breathing-coordinate checks in the common oscillator representation."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_ct_quad as quad
from docs.branch_physics import ce_ct_vib as vib


def test_unequal_curvatures_analytic_origin():
    k, mass = 2.0, 13000.0
    slope = np.array([0.16, -0.18])
    second = np.array([11.0, -1.0])
    vertical = np.array([0.12, 0.26])
    mu = np.array([[0.3, 0.1, -0.4], [-0.1, 0.25, 0.3]])
    out = quad.spectrum(vertical, mu, np.diag(slope), k, mass, 124, np.diag(second))
    energies = np.array(out["energy_eV"]) / HARTREE_EV
    f = np.array(out["oscillator_strength"])
    # Integrate the product of two normalized, displaced Gaussian vacua.
    w = np.sqrt(k / mass)
    a = np.sqrt((k + second) / mass)
    x = -slope / (k + second)
    threshold = vertical + (a - w) / 2 + slope * x / 2
    p00 = 2 * np.sqrt(a * w) / (a + w) * np.exp(-mass * a * w * x**2 / (a + w))
    idx = np.argmin(np.abs(energies[:, None] - threshold), axis=0)
    np.testing.assert_allclose(energies[idx], threshold, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        f[idx], 2 * threshold * np.sum(mu**2, axis=1) * p00 / 3, rtol=0, atol=1e-12
    )
    with pytest.raises(ValueError, match="unbound"):
        quad.spectrum(vertical, mu, np.diag(slope), k, mass, 64, -k * np.eye(2))


def test_phase_and_linear_limit():
    args = (
        np.array([0.18, 0.25]),
        np.array([[0.3, 0.2, -0.3], [-0.3, 0.05, 0.1]]),
        np.array([[0.12, 0.15], [0.15, -0.1]]),
        1.9,
        11000.0,
        64,
    )
    reference = vib.spectrum(*args)
    common = quad.spectrum(*args, np.zeros((2, 2)))
    sign = np.diag([-1.0, 1.0])
    h = np.array([[3.0, 0.77], [0.77, -0.55]])
    out = quad.spectrum(*args, h)
    rotated = quad.spectrum(
        args[0], sign @ args[1], sign @ args[2] @ sign, *args[3:], sign @ h @ sign
    )
    for k in ("energy_eV", "oscillator_strength"):
        np.testing.assert_allclose(common[k], reference[k], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rotated[k], out[k], rtol=0, atol=1e-12)
    missing = quad.spectrum(*args, sign @ h @ sign)
    assert abs(out["sum_f"] - missing["sum_f"]) > 1e-5


def test_full_occupied_transport_evidence():
    p = Path(quad.__file__).resolve()
    record = json.loads(p.with_suffix(".json").read_bytes())
    for name, digest in record["sha256"].items():
        assert quad.ce_structure.sha(p.parents[2] / name) == digest
    parents = [
        json.loads(p.with_name(f"ce_ct_{name}.json").read_bytes())
        for name in ("vib", "mix")
    ]
    assert record["wall_s"] > 0 and record["load_ok"] == (max(record["load"]) < 16)
    for a, b, c in zip(
        record["results"], parents[0]["results"], parents[1]["results"], strict=True
    ):
        check = quad._case(b, c)
        assert a["constrained"] == check["constrained"]
        assert a["relative_error"] < 1e-3
        assert (
            a["cutoff_errors"]["energy_eV"] < 1e-8
            and a["cutoff_errors"]["oscillator_strength"] < 1e-10
        )
        assert a["sticks"]["sum_f"] == pytest.approx(
            sum(a["sticks"]["oscillator_strength"]), abs=1e-10
        )
        np.testing.assert_allclose(
            a["sticks"]["energy_eV"][:12],
            check["sticks"]["energy_eV"][:12],
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            a["sticks"]["oscillator_strength"][:12],
            check["sticks"]["oscillator_strength"][:12],
            rtol=0,
            atol=1e-10,
        )
        assert (
            a["gap_hessians_Ha_bohr2"][-1][0][0]
            > 10 * b["checks"][-1]["curvature_Ha_bohr2"]
        )
