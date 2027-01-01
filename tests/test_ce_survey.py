"""Experimental agreement is per specimen and uses the two absolute wavenumbers."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_survey as survey
from scripts.experimental_sources import ce_film


def read(name):
    return json.loads(Path(survey.__file__).with_name(f"ce_{name}.json").read_bytes())


def test_interval_incompatibility():
    x = 1e7 / np.array([[450, 340], [460, 340]])
    b = survey.bound(x)
    np.testing.assert_allclose(b["lower_relative"], [1 / 91, 0])
    assert b["lower_cm1"][0] > b["upper_cm1"][0]
    for bad in ([], [[np.nan, 2]], [[2, 1]], [[1]], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            survey.bound(bad)


def test_common_gauge():
    pytest.importorskip("pyscf")
    rng = np.random.default_rng(54)
    a = rng.normal(size=(3, 12, 12))
    h = a + a.swapaxes(1, 2)
    up = survey._lift(h)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(up),
        np.repeat(np.linalg.eigvalsh(h), 2, axis=1),
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ValueError):
        survey._lift(a)
    with pytest.raises(ArithmeticError, match="replay"):
        survey._delta({"bands_cm1": [0] * 5}, {"bands_cm1": [1] * 5})


def test_crossed_results(tmp_path):
    d = read("survey")
    lab = tmp_path / "lab.sqlite"
    film = ce_film.build(lab)
    assert d["observations"] == film
    g = read("grid128")
    assert 0 < g["ion"]["mae_cm1"] < read("radial_check")["ion"]["mae_cm1"]
    assert g["ion"]["pole_slots"] == 44228955
    assert max(g["ion"]["ph_dimensions"]) == 2472
    assert g["ion"]["timing"]["wall_s"] <= g["wall_excluding_host_scf_s"]
    obs = survey.ce_vertex.score(g["ion"], lab)
    studies = dict(
        paterek=survey.ce_efg.read(lab), zapadlik=survey.ce_mg.read(lab), film=film
    )
    rows = d["static128"]
    assert len(rows) == 11
    extra = read("diffuse")
    assert len(extra["results"]) == 3
    for p, q in zip(rows[8:], extra["results"], strict=True):
        assert p["frame_sha256"] == q["frame_sha256"]
        assert q["ground"]["host"]["dipole_residual"] < 1e-10
        for k in ("host", "ghost"):
            r = q["ground"][k]
            assert (
                r["gradient_Ha"] < 1e-10
                and r["fock_error_Ha"] < 1e-8
                and r["energy_error_Ha"] < 1e-8
            )
    for i, r in enumerate(rows):
        assert r["case"] == i
        assert max(r["metric"].values()) < 1e-10
        assert r["replay"]["bands_cm1"] < 1e-7
        assert r["replay"]["oscillator_strength"] < 1e-10
        b = r["bands"]
        assert len(b["bands_cm1"]) == len(b["oscillator_strength"]) == 5
        assert np.all(np.diff(b["bands_cm1"]) > 0) and min(b["oscillator_strength"]) > 0
        s = survey.ce_precision.score(b["bands_cm1"], obs, studies)
        for k, v in s.items():
            assert b[k] == v
    for r in d["comparisons"]:
        pairs = np.array(r["doublet_cos2"])
        assert pairs.shape == (12, 2)
        assert r["retained"] == (np.min(pairs[[0, 7, 8]]) > 0.5)
        assert np.max(pairs) < 1 + 1e-10
        for v in r["principal_cos2"].values():
            assert len(v) == 12 and 0.5 < min(v) <= max(v) < 1 + 1e-10
        for k, delta in r["delta"].items():
            np.testing.assert_array_equal(
                delta,
                np.subtract(rows[r["stop"]]["bands"][k], rows[r["start"]]["bands"][k]),
            )
    assert d["common_bulk"] == survey.bound(
        [rows[0]["bands"][k]["observed_cm1"] for k in survey.BULK]
    )
    for k, groups in d["vertex_film"].items():
        ref = read(k)["bands"]
        assert groups.keys() == ref.keys()
        for j, g in groups.items():
            assert (
                g
                == survey.ce_precision.score(ref[j]["bands_cm1"], obs, studies)["film"]
            )


@pytest.mark.parametrize("sample", survey.BULK)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="fixed cc-pV5Z second band remains too low",
)
def test_two_bands(sample):
    assert (
        max(abs(np.array(read("survey")["static128"][5]["bands"][sample]["relative"])))
        <= 0.01
    )


def test_branch_overlap_invariant_under_independent_kramers_rotations():
    pytest.importorskip("pyscf")
    from scipy.linalg import block_diag

    rng = np.random.default_rng(94)

    def unitary(n):
        x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        return np.linalg.qr(x)[0]

    a = unitary(24)
    b = a @ block_diag(*(unitary(2) for _ in range(12)))
    np.testing.assert_allclose(survey.doublets(a, b, np.eye(12)), 1, rtol=0, atol=1e-12)
    swapped = b[:, np.r_[0:14, 16:18, 14:16, 18:24]]
    v = np.array(survey.doublets(a, swapped, np.eye(12)))
    assert np.max(v[7:9]) < 1e-20
    with pytest.raises(ValueError, match="overlap norm"):
        survey.doublets(a, b, np.eye(12) * 1.1)


def test_diffuse_and_angular_limits_are_distinct():
    d = read("survey")
    rows = d["static128"]

    def passed(index):
        b = rows[index]["bands"]
        return {
            k
            for k in (*survey.BULK, "film", "zapadlik")
            if max(map(abs, b[k]["relative"])) <= 0.01
        }

    assert passed(7) == {survey.transfer.SECOND, "film", "zapadlik"}
    assert passed(9) == {"paterek"}
    assert not passed(10)
    assert all(r["retained"] for r in d["comparisons"])
    assert [(r["start"], r["stop"]) for r in d["comparisons"]] == list(survey.PAIRS)
    increments = {
        (r["start"], r["stop"]): np.array(r["delta"]["bands_cm1"][:2])
        for r in d["comparisons"]
    }
    assert np.all(increments[2, 10] > increments[8, 9]) and min(increments[8, 9]) > 900
    assert max(abs(increments[4, 5])) < 1
