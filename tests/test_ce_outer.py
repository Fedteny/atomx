"""Paired Ce spinor, structure and oxygen checks. No fitted crystal offset."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_multipole, ce_outer, ce_outer_checks, ce_outer_reduce

HERE = Path(__file__).resolve().parents[1] / "docs/branch_physics"


def study():
    return json.loads((HERE / "ce_outer.json").read_bytes())


def test_registered_grid_and_gas():
    ion = study()["gas"]["ion"]
    assert ce_multipole.budget(128) == ce_multipole.budget(129) == (45_000_000, 2500)
    assert ce_multipole.budget(132) == (50_000_000, 2700)
    assert ion["pole_slots"] == 46_969_542 and max(ion["ph_dimensions"]) == 2553
    assert (
        ion["mae_cm1"]
        < json.loads((HERE / "ce_grid128.json").read_bytes())["ion"]["mae_cm1"]
    )
    assert max(abs(x["relative"]) for x in ion["lines"].values()) < 0.01
    assert ce_outer_reduce.radial(ion)[0] == 0
    ion["states"][1]["residue"] = 1.001
    with pytest.raises(ValueError):
        ce_outer_reduce.radial(ion)
    with pytest.raises(ValueError):
        ce_multipole.solve(129)


def test_crystal_identity_and_oxygen_precision():
    xyz = np.array([0.2805908, 0.100948, 0.199382])
    orbit = ce_outer._orbit(xyz)
    assert orbit.shape == (96, 3)
    assert min(np.linalg.norm(orbit - xyz, axis=1)) < 1e-14
    base = ce_outer.structure("common")[0]
    for name in ce_outer.TRANSFER:
        frame, meta = ce_outer.structure(name)
        assert 12.008476 < meta["cell_A"] < 12.013001
        np.testing.assert_array_equal(frame[4], base[4])
        assert not np.array_equal(frame[3], base[3])
    for name in ce_outer.POWDER:
        frame, meta = ce_outer.structure(name)
        np.testing.assert_array_equal(frame[4], frame[3])
        assert meta["source"] == "series average XRD"
    with pytest.raises(ValueError):
        ce_outer.structure("zapadlik")
    with pytest.raises(ValueError):
        ce_outer.model(13)


def test_panel_and_signed_replay():
    data = study()
    assert len(data["rows"]) == 13
    assert len(data["comparisons"]) == 34
    assert all(c["retained"] for c in data["comparisons"])
    for i, row in enumerate(data["rows"]):
        name, basis, spec = ce_outer.model(i)
        assert (name, basis) == (row["structure"]["geometry"], row["basis"])
        assert row["radial_sha256"] == data["gas"]["sha"]
        for (b, n), v in zip(spec, row["variants"], strict=True):
            assert (b, n) == (v["outer"].get("basis", "none"), v["outer"]["count"])
            assert 0 <= v["replay"]["bands_cm1"] < 1e-7
            assert 0 <= v["replay"]["oscillator_strength"] < 1e-10
            assert np.min(v["bands"]["oscillator_strength"]) > 0
            assert max(v["metric"].values()) < 1e-10
            assert v["ground"]["host"]["gradient_Ha"] < 1e-10
            target = name if name in ce_outer.TRANSFER else "series"
            score = v["bands"][target]
            np.testing.assert_allclose(
                np.array(v["bands"]["bands_cm1"][:2]) / score["observed_cm1"] - 1,
                score["relative"],
                atol=1e-14,
                rtol=0,
            )
    for i in (1, 3):
        cases = data["rows"][i]["variants"]

        def pair(j, cases=cases):
            return np.array(cases[j]["bands"]["bands_cm1"][:2])

        assert max(abs(pair(3) - pair(1))) < 4
        assert min(abs(pair(4) - pair(1))) > 400


def test_full_exterior_exchange_control():
    rows = study()["rows"][1]["variants"]
    exact = json.loads((HERE / "ce_outer_exact.json").read_bytes())
    for x, j in zip(exact["cases"][0]["rows"], (1, 4, 5), strict=True):
        y = rows[j]
        assert x["outer"]["exchange"] == "four-center K"
        for k in ("basis", "count", "primitive_sha256", "orbital_Ha", "nuclear_Ha"):
            assert x["outer"][k] == y["outer"][k]
        assert (
            x["ground"]["ghost"]["basis_sha256"] == y["ground"]["ghost"]["basis_sha256"]
        )
        assert x["ground"]["host"]["gradient_Ha"] < 1e-10
        assert x["replay"]["oscillator_strength"] < 1e-10
        np.testing.assert_allclose(
            np.subtract(x["bands"]["bands_cm1"], y["bands"]["bands_cm1"]),
            x["delta_cm1"],
            rtol=0,
            atol=1e-10,
        )


def test_reference_groups_and_four_center_ablation():
    exact = json.loads((HERE / "ce_outer_exact.json").read_bytes())
    report = json.loads((HERE / "ce_outer_checks.json").read_bytes())
    rows = list(ce_outer_checks.samples(study(), exact))
    assert report["samples"] == rows
    assert [row["reference"] for row in rows] == [
        *ce_outer.TRANSFER,
        "series",
        "series",
        "series",
    ]
    assert report["powder_references"] == 1
    assert [row["four_center"]["within_one_percent"] for row in rows] == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert [row["spectral"]["within_one_percent"] for row in rows] == [
        True,
        True,
        False,
        True,
        False,
        False,
        False,
    ]
    exact["cases"][2]["geometry"] = "film"
    with pytest.raises(ValueError, match="unpaired"):
        list(ce_outer_checks.samples(study(), exact))
    transport = json.loads((HERE / "ce_ct_transport.json").read_bytes())
    assert list(ce_outer_checks.edge(transport)) == report["local_vibronic"]
    assert [r["sticks_below_reported_onset"] for r in report["local_vibronic"]] == [
        8,
        4,
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Four-center EFG, film and powder remain outside 1%",
)
def test_every_sample():
    report = json.loads((HERE / "ce_outer_checks.json").read_bytes())
    assert all(row["four_center"]["within_one_percent"] for row in report["samples"])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Inner and exterior diffuse response not converged within 1%",
)
def test_joint_oxygen_stability():
    rows = study()["rows"]
    relative = []
    for i, j in ((1, 1), (3, 4)):
        a = rows[i]["variants"][j]["bands"]["bands_cm1"][:2]
        b = rows[3]["variants"][1]["bands"]["bands_cm1"][:2]
        relative.extend(abs(np.divide(a, b) - 1))
    assert max(relative) <= 0.01
