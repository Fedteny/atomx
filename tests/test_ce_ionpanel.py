"""Require matched samples, AO frames, field ablations and basis sensitivity."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_ionpanel as panel


def read(name):
    return json.loads((panel.HERE / f"ce_{name}.json").read_bytes())


def row(i):
    return next(r for r in read("ionpanel")["rows"] if r["index"] == i)


def check(v):
    e = v["exterior"]
    assert abs(e["electrons"] - 10 * e["count"]) < 1e-9
    assert 0 < e["metric_min"] <= e["metric_max"]
    assert max(e["defect"], e["orthogonality"]) < 1e-10 < e["independent_defect"]
    assert max(v["metric"].values()) < 1e-10
    assert (
        v["replay"]["bands_cm1"] < 1e-6 and v["replay"]["oscillator_strength"] < 1e-10
    )
    assert (
        v["bands"]["min_d_weight"] > 0.95 and min(v["bands"]["oscillator_strength"]) > 0
    )
    g = v["ground"]
    assert g["host"]["dipole_residual"] < 1e-10
    for label, n in (("gas", 26), ("ghost", 26), ("host", 106)):
        assert g[label]["electrons"] == n
        assert g[label]["gradient_Ha"] < 1e-10


def test_complete_grid():
    data = read("ionpanel")
    assert [r["index"] for r in data["rows"]] == list(panel.CASES)
    assert len(set(r["radial_sha"] for r in data["rows"])) == 1
    for r in data["rows"]:
        name, basis, specs = panel.model(r["index"])
        assert r["structure"]["geometry"] == name and r["basis"] == basis
        assert [
            (v["exterior"]["basis"], v["exterior"]["count"])
            for v in r["variants"]
            if not v["independent_penalty"]
        ] == specs
        for v in r["variants"]:
            check(v)
            assert np.min(v["cos2"]) > 0.95
    variants = row(1)["variants"]
    for a, b in ((0, 1), (2, 3)):
        v, u = variants[a], variants[b]
        assert not v["independent_penalty"] and u["independent_penalty"]
        assert v["exterior"] == u["exterior"]
        assert v["ground"]["ghost"] == u["ground"]["ghost"]
        assert (
            np.min(
                np.subtract(v["bands"]["bands_cm1"][:2], u["bands"]["bands_cm1"][:2])
            )
            > 1
        )


def test_sample_contract():
    data = read("ionpanel")
    old = read("outer_exact")
    samples = [panel.compare(r, old) for r in data["rows"] if r["index"] >= 6]
    assert samples == data["samples"]
    assert [s["name"] for s in samples if s["within_one_percent"]] == [
        "yag-xu-2007",
        "yag-assylbayev-2025",
        "film",
    ]
    assert all(
        np.all(np.abs(s["joint"]) < np.abs(s["independent"])) for s in samples[:4]
    )
    assert len({tuple(s["observed"]) for s in samples[4:]}) == 1
    assert len({r["site_sha256"] for r in data["rows"] if r["index"] >= 6}) == 7


@pytest.mark.parametrize("i", [8, 9])
def test_crossed_augmentation(i):
    base = row(i)
    r = read(f"cross{i}")
    for k in ("site_sha256", "radial_sha", "index", "structure", "aux"):
        assert r[k] == base[k]
    pairs = [(v["basis"], v["exterior"]["basis"]) for v in r["variants"]]
    assert pairs == [
        ("aug-cc-pvtz", "aug-cc-pvdz"),
        ("aug-cc-pvqz", "cc-pvdz"),
        ("aug-cc-pvqz", "aug-cc-pvdz"),
    ]
    geo = base["structure"]["geometry"]
    for v in r["variants"]:
        check(v)
        assert (
            v["exterior"]["geometry_hash"]
            == base["variants"][0]["exterior"]["geometry_hash"]
        )
        assert (
            v["bands"][geo]["observed_cm1"]
            == base["variants"][0]["bands"][geo]["observed_cm1"]
        )
        ref = next(x for x in read("ionpanel")["rows"] if x["basis"] == v["basis"])
        for k in ("host", "ghost", "gas"):
            assert (
                v["ground"][k]["basis_sha256"]
                == ref["variants"][0]["ground"][k]["basis_sha256"]
            )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Individual external bands exceed one percent",
)
def test_one_percent():
    assert all(s["within_one_percent"] for s in read("ionpanel")["samples"])


@pytest.mark.parametrize("i", [8, 9])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Oxygen space changes the experimental verdict or exceeds the budget",
)
def test_basis_stability(i):
    base = row(i)
    u = [*base["variants"], *read(f"cross{i}")["variants"]]
    e = np.array([v["bands"]["bands_cm1"][:2] for v in u])
    x = u[0]["bands"][base["structure"]["geometry"]]["observed_cm1"]
    assert np.all(np.ptp(e, axis=0) / x <= 0.01)
