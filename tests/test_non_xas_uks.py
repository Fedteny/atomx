"""The spin control changes the variational space but not the hole identity."""

import json
from copy import deepcopy

import numpy as np
import pytest

from docs.non_xas import uks, xps


def test_beta_hole_follows_ref_permutation():
    c = np.eye(5)
    perm = [1, 4, 2, 0, 3]
    e = np.array([-16.0, -15.0, -0.5, 0.3, 1.0])
    occ, idx, overlap = uks.occupations(
        np.array([e, e[perm]]), np.array([c, c[:, perm]]), np.eye(5), c[:, 0], 6
    )
    assert idx == 3 and overlap == 1
    np.testing.assert_array_equal(occ, [[1, 1, 1, 0, 0], [1, 0, 1, 0, 0]])
    with pytest.raises(ArithmeticError):
        uks.occupations(np.array([e, e]), np.array([c, c]), np.eye(5), c[:, 2], 6)


def test_all_spin_states():
    data = json.loads((uks.HERE / "uks.json").read_text())
    control = uks.HERE / "scan3.json"
    assert data["solver_sha256"] == xps.core.sha(uks.__file__)
    assert data["control_sha256"] == xps.core.sha(control)
    assert data["geometry_sha256"] == xps.core.GEOMETRY_SHA256
    assert not data["failures"]
    r = data["molecules"]
    baseline = json.loads(control.read_text())
    hs = [h for m in r.values() for line in m["lines"].values() for h in line["holes"]]
    assert len(hs) == 23
    for h in hs:
        assert h["gradient_Ha"] <= 1e-5 and h["orthogonality"] <= 1e-7
        assert min(h["overlap"], h["final_weight"]) >= 0.9
        np.testing.assert_allclose(
            h["trace_DS"],
            [(h["n_electrons"] + 1) // 2, h["n_electrons"] // 2],
            atol=1e-7,
            rtol=0,
        )
    verdict = uks.score(r, baseline)
    assert verdict == data["score"]
    assert verdict["hypothesis"]
    bad = deepcopy(r)
    bad["nitrogen"]["lines"]["N1s"]["holes"][1]["frozen_energy_Ha"] += 0.1
    with pytest.raises(ValueError, match="different frozen states"):
        uks.score(bad, baseline)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The open-shell UKS solution is spin contaminated",
)
def test_spin_gate():
    assert json.loads((uks.HERE / "uks.json").read_text())["score"]["spin_pass"]
