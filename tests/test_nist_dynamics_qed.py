"""Independent analytic controls, live calculations and archived failure gates."""

import json

import numpy as np
import pytest

from atomx.properties.transitions import screening_response as sr
from docs.nist_dynamics import qed


@pytest.fixture(scope="module")
def radial():
    return sr.CoulombContact(80)


@pytest.fixture(scope="module")
def saved():
    return json.loads((qed.HERE / "qed.json").read_text())


@pytest.mark.parametrize("rank", [0, 1, 10, 17])
def test_origin_cell_integral_and_reciprocity(rank):
    x, w = np.polynomial.legendre.leggauss(22)
    r, w = (1 + x[None, :]) / 2, w[None, :] / 2
    field = sr._Slater(r, w, rank)
    a, b = r**2, r**3
    # Integrate the two triangles of r^2 s^2 min(r,s)^k/max(r,s)^(k+1).
    assert np.sum(w * a * field(a)) == pytest.approx(2 / (5 * (rank + 3)), abs=1e-13)
    assert np.sum(w * a * field(b)) == pytest.approx(
        np.sum(w * b * field(a)), abs=1e-14
    )


def test_contact_trace_and_angular_phases(radial):
    q = qed.contact(radial)
    np.testing.assert_allclose(q["ls"], qed.EXPECTED, atol=2e-6, rtol=0)
    assert q["contact"][0][1] == pytest.approx(1 / (8 * np.pi), abs=1e-10)
    assert q["contact"][2][1] == q["contact"][3][1] == 0
    assert q["one_s_trace_error"] < 1e-11
    assert q["holes"]["all"]["K"] != q["holes"]["one_s_only"]["K"]
    np.testing.assert_allclose(q["holes"]["all"]["L2"], q["holes"]["all"]["L3"])
    # A pure off-diagonal operator has opposite signed diagonal shifts.
    jj = qed.ls_to_jj([0] * 7 + [1])
    np.testing.assert_allclose(
        jj[[4, 5, 7]], [2 * np.sqrt(2) / 3, -2 * np.sqrt(2) / 3, 1 / 3]
    )


def test_bethe_insertions(radial):
    q = sr.bethe_response_1s2(radial)
    assert q["trk"] == pytest.approx(1, abs=1e-8)
    assert q["beta"] == pytest.approx(2.98412856, abs=1e-8)
    assert q["derivative"] == pytest.approx(-0.01229928, abs=1e-6)
    assert q["external"] < -0.14 and q["insertion"] > 0.12
    assert q["derivative"] == pytest.approx(q["finite_field"], abs=1e-6)
    assert abs(q["derivative_sum_rule_error"]) < 1e-6
    v = sr.bethe_response_1s2(radial, gauge="velocity")
    assert v["external"] > -0.04
    assert v["derivative"] == pytest.approx(v["finite_field"], abs=1e-7)
    assert v["derivative"] == pytest.approx(q["derivative"], abs=1e-6)
    with pytest.raises(ValueError):
        sr.bethe_response_1s2(radial, gauge="unknown")


def test_double_exchange_interference(radial):
    for same, scalar in ((True, 0), (False, 1 / 3)):
        g = sr._magnetic_sum(0, 0, 0, 0, 1, 1, same)
        assert np.sum(g) == pytest.approx(scalar, abs=1e-12)
    d = sr.double_excitations(radial, 2)
    assert d["helium"][0] == pytest.approx(-0.01433, abs=2e-6)
    for pair, v in d["holes"]["L23"].items():
        assert max(v) <= 1e-12
        np.testing.assert_allclose(v, d["holes"]["L23_m1"][pair], atol=1e-12)


def test_live_screened_vp():
    x = sr.screened_uehling_1s2(92, 5.86, 120, 128)
    assert sum(x["graph_a_eV"]) == pytest.approx(2.493, abs=0.002)
    assert sum(x["graph_b_eV"]) == pytest.approx(0.256, abs=0.001)
    assert sum(x["negative_eV"]) > 0.027
    assert x["graph_b_eV"][1] > 0.1
    np.testing.assert_allclose(x["bare_Ha"], x["reference_Ha"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(x["graph_a_eV"], x["finite_a_eV"], atol=1e-6, rtol=0)


def test_no_missing_or_unmatched_input(saved, radial):
    raw = saved["raw"]
    with pytest.raises(ValueError):
        qed.vp_checks(raw["vp"][:-1])
    with pytest.raises(ValueError):
        qed.uranium(dict(raw["vp"][-1], rms_fm=5.53), {})
    with pytest.raises(ValueError):
        qed.stats({"w": 1.0})
    with pytest.raises(ValueError):
        radial.pair("2s", "2s", 1)
    with pytest.raises(ValueError):
        sr.double_excitations(radial, 17)
    with pytest.raises(ValueError):
        sr.screened_uehling_1s2(92, 0.0)


def test_rescore_and_no_double_counting(saved):
    assert saved["source_sha256"] == qed.sources()
    report = qed.score(saved["raw"])
    assert report == saved["report"]
    assert all(
        report["gates"][k]
        for k in ("contact", "helium", "extended_doubles", "vp", "beta", "gauges")
    )
    rows = report["uranium"]["panel"]
    change = 2.749 - sum(report["vp"]["92"]["ab_eV"])
    for label in ("w", "x", "y", "z"):
        current, old, off = (rows[k]["lines_eV"][label] for k in ("vp", "old", "off"))
        assert current - old == pytest.approx(change, abs=5e-10)
        assert off - old == pytest.approx(2.749, abs=5e-10)


@pytest.mark.parametrize(
    "gate", ["a50", "initial_doubles", "experiment", "literature_closure"]
)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Recorded independent targets remain unresolved",
)
def test_retained_failure(saved, gate):
    assert qed.score(saved["raw"])["gates"][gate]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Finite box misses hydrogen high-energy tail",
)
def test_unmodified_box_bethe(saved):
    assert abs(saved["raw"]["nr"][-1]["terms"]["bethe"]["box_beta"] - 2.98412856) < 1e-8
