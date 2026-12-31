"""Closed-shell x-ray emission. Retain the failed experimental challenge."""

import json

import pytest

from atomx.properties.transitions.k_emission import _line, k_alpha_doublet
from docs.non_xas.xes import HERE, PANEL, report


def test_three_independent_vacancies():
    z, a, config = PANEL["Ne"]
    r = k_alpha_doublet(z, config, mass_number=a, ns=80)
    for hole, q in [("K", "1s1/2"), ("L2", "2p1/2"), ("L3", "2p3/2")]:
        occ = r["states"][hole]["occupation"]
        assert sum(occ.values()) == 9
        assert occ[q] == (3 if hole == "L3" else 1)
    assert r["lines"]["KL2"]["photon_eV"] == pytest.approx(849.44135, abs=1e-3)
    assert r["splitting_eV"] == pytest.approx(0.09330, abs=1e-3)
    assert r["kl3_fraction"] == pytest.approx(2 / 3, abs=0.002)
    assert r["lines"]["KL3"]["terms_eV"]["Breit"] < 0
    with pytest.raises(ArithmeticError):
        _line(r["states"]["L3"], r["states"]["K"])


@pytest.mark.parametrize(
    "z,config,a",
    [(11, "1s2 2s2 2p6 3s1", 23), (12, "1s2 2s2 2p6", 24), (10, "1s2 2s2 2p6", 8)],
)
def test_reject_open_or_charged_parent(z, config, a):
    with pytest.raises(ValueError):
        k_alpha_doublet(z, config, mass_number=a)


def test_resolved_panel():
    data = json.loads((HERE / "xes.json").read_text())
    r = report(data["cases"])
    assert r["summary"] == data["summary"]
    assert r["radial_pass"]
    assert len(r["signed_error_eV"]["full"]) == 5
    assert "Ne" not in r["signed_error_eV"]["full"]
    assert r["summary"]["full"]["mae_eV"] < r["summary"]["DF_Breit"]["mae_eV"]
    data["cases"]["Mg"]["160"]["states"]["K"]["occupation"]["1s1/2"] += 1
    with pytest.raises(ValueError, match="hole state"):
        report(data["cases"])


@pytest.mark.xfail(
    strict=True,
    reason="Kα numerical grid passes, absolute and split errors exceed NIST",
)
def test_nist_full_challenge():
    assert report(json.loads((HERE / "xes.json").read_text())["cases"])["passed"]


def test_reject_relabelled_archive():
    from docs.non_xas.xes import replay

    data = json.loads((HERE / "xes.json").read_text())
    data["sources"].clear()
    with pytest.raises(ValueError, match="source drift"):
        replay(data)


def test_live_numpy_values_use_json_boolean_gates():
    import numpy as np

    cases = json.loads((HERE / "xes.json").read_text())["cases"]
    for runs in cases.values():
        for data in runs.values():
            for line in data["lines"].values():
                line["photon_eV"] = np.float64(line["photon_eV"])
            data["splitting_eV"] = np.float64(data["splitting_eV"])
    value = json.loads(json.dumps(report(cases), allow_nan=False))
    assert value["radial_pass"] is True
    assert value["passed"] is False


def test_default_live_dispatch_matches_every_pair(monkeypatch):
    from docs.non_xas import xes

    cases = json.loads((HERE / "xes.json").read_text())["cases"]
    calls = []

    def calculate(z, config, *, mass_number, ns):
        (name,) = [
            key for key, model in PANEL.items() if model == (z, mass_number, config)
        ]
        calls.append((name, ns))
        return cases[name][str(ns)]

    monkeypatch.setattr(xes, "k_alpha_doublet", calculate)
    assert xes.compute() == cases
    assert calls == [(name, n) for name in PANEL for n in xes.GRIDS]
    with pytest.raises(ValueError):
        xes.compute(0)
