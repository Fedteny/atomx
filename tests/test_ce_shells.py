"""Angular, radial, auxiliary and atomic controls of the Ce scalar embedding."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_shells as sh

PATH = Path(sh.__file__).with_suffix(".json")


def test_angular_nesting():
    pytest.importorskip("pyscf")
    from pyscf import gto

    h = gto.basis.load("cc-pv5z", "O")
    g = sh.oxygen("cc-pv5z-spdfg")
    f = sh.oxygen("cc-pv5z-spdf")
    assert g == [x for x in h if x[0] != 5]
    assert f == [x for x in g if x[0] != 4]
    assert len(h) > len(g) > len(f)
    with pytest.raises(ValueError, match="unregistered"):
        sh.oxygen("other")


def test_frames_and_gas():
    base = json.loads(sh.BASE.read_bytes())
    d = json.loads(PATH.read_bytes())
    rows = d["results"]
    assert len(rows) == len(sh.SETTINGS)
    for i, r in enumerate(rows):
        name, aux = sh.SETTINGS[i]
        assert r["source"]["oxygen_basis"] == name
        assert r["source"]["auxiliary_basis"] == {"Ce": sh.ce_oxygen.AUX, "O": aux}
        assert r["check_ion"] == sh.ce_speed.check_ion(r["ion"], base["ion"])
        assert 0 < r["ion"]["timing"]["wall_s"] < r["wall_s"]
        g = r["ground"]
        assert (
            g["host"]["nao"]
            == g["ghost"]["nao"]
            == [517, 517, 501, 557, 701, 789, 789, 589][i]
        )
        assert (
            g["host"]["naux"] == g["ghost"]["naux"] == (1054 if i in (0, 6) else 1606)
        )
        assert g["host"]["dipole_residual"] < 1e-10
        assert g["frame"]["df_forbidden"] < 1e-8
        assert g["workspace_bytes"] <= 18 * 1024**3
        for key, n in (("host", 106), ("ghost", 26)):
            r0 = g[key]
            assert r0["electrons"] == n
            assert r0["gradient_Ha"] < 1e-10 and r0["gap_Ha"] > 0
            assert max(r0["fock_error_Ha"], r0["energy_error_Ha"]) < 1e-8
        delta = np.array(r["matrix_Ha"])
        assert delta.shape == (12, 12)
        np.testing.assert_allclose(delta, delta.T, atol=1e-11, rtol=0)
        trace = np.sum(r["inside"]["levels_Ha"]) - np.sum(r["empty"]["levels_Ha"])
        assert abs(np.trace(delta) - trace) < 1e-10
        assert r["bands"]["min_d_weight"] > 0.95
        assert r["bands"]["max_ground_d_weight"] < 0.01
    # Historical SCF had different initialization and tolerance. Record its
    # discrepancy separately from exact speed equivalence.
    for k, t in (("bands_cm1", 0.001), ("oscillator_strength", 1e-8)):
        np.testing.assert_allclose(
            rows[0]["bands"][k], base["bands"][k], rtol=0, atol=t
        )
    checks = {}
    for p in d["comparisons"]:
        a, b = p["start"], p["stop"]
        for v in p["principal_cos2"].values():
            assert len(v) == 12 and 0.5 < min(v) <= max(v) < 1 + 1e-10
        for k, value in p["delta"].items():
            np.testing.assert_array_equal(
                value, np.subtract(rows[b]["bands"][k], rows[a]["bands"][k])
            )
        checks[a, b] = np.array(p["delta"]["bands_cm1"][:2])
    assert np.max(abs(checks[4, 5])) < 1
    assert np.max(abs(checks[3, 4])) < 5
    assert np.max(abs(checks[6, 5])) < 10
    assert np.min(checks[2, 5]) > 300
    assert np.min(checks[1, 7]) > 600
