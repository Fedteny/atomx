"""Temperature channels, power balance, state identity and CPU topology."""

import json
import os

import numpy as np
import pytest

from docs.branch_physics import ce_dispatch, ce_transmit, ce_twin
from docs.branch_physics import ce_thermal as th
from scripts.experimental_sources import ce_temperature as obs


def read(k):
    return json.loads((th.HERE / f"ce_{k}.json").read_bytes())


def test_synthetic_figure_pairing_and_rejection(tmp_path):
    image = np.full((372, 407, 3), 255, np.uint8)
    for i, t in enumerate(obs.TEMPERATURES):
        x = round(58 + t * 317 / 600)
        image[220 - i : 226 - i, x - 3 : x + 3] = [10, 10, 255]
        image[136 + i : 142 + i, x - 3 : x + 3] = [255, 10, 10]
    xy, a = obs.centroids(image)
    assert xy.shape == (8, 2, 2)
    assert np.all(np.diff(a, axis=0) * [1, -1] > 0)
    np.testing.assert_allclose(a[0], (324.5 - np.array([222.5, 138.5])) * 50 / 271.5)
    image[120:160, 100:135] = 255
    with pytest.raises(ArithmeticError):
        obs.centroids(image)
    path = tmp_path / "unregistered.pdf"
    path.write_bytes(b"not the source")
    with pytest.raises(ValueError, match="unreviewed"):
        list(obs.records(path))


def test_anchor_sign_and_each_wavelength_must_pass():
    r = np.arange(8)[:, None] * np.array([0.15, -0.05]) + 1
    assert th.contrast(r, r * [20, 12])["both"]
    assert not th.contrast(r, np.ones_like(r))["both"]
    assert not th.contrast(r, r[:, ::-1])["both"]
    v = r.copy()
    v[-1, 1] = 1.01
    s = th.contrast(r, v)
    assert not s["both"] and s["channels"][1]["mae"] < 0.2
    v[0, 1] = 0
    assert not th.contrast(r, v)["channels"][1]["valid"]
    with pytest.raises(ValueError):
        th.contrast(r, v[:-1])


def test_separate_refraction_from_absorption():
    # Far enough from an artificial oscillator for both Gaussian tails to vanish.
    line = dict(center=13000.0, sigma=10.0, area=1e-5, population=1.0)
    a = th.alpha([line], 12.0)
    assert np.all(a["ce"] == 0)
    assert np.all(abs(a["dispersion"]) > 0)
    np.testing.assert_allclose(a["excess"], a["dispersion"], atol=1e-15)
    b = th.alpha([line], 12.0, 0.0)
    np.testing.assert_allclose(b["excess"], 0.0, atol=1e-15)


@pytest.mark.parametrize("size,key", [("8", "light_film"), ("16", "joint_light_film")])
def test_replay_native_temperature_predictions(size, key):
    m = read("transmit_modes")["modes"][size]
    d = read(key)["prediction"]["thermal"]
    cold = ce_transmit.bulk(d, m, 123, th.NM, ce_per_formula=0.003)
    p = th.predict(d, m)
    archive = read("thermal")
    for case, s in p["absorption_cm_1"].items():
        old = archive["predictions"][size]["absorption_cm_1"][case]
        np.testing.assert_allclose(s["total"], old["total"], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(
            np.subtract(s["excess"], s["ce"]), s["dispersion"], atol=1e-12
        )
        if case != "dft_first":
            np.testing.assert_allclose(s["excess"][0], cold, atol=1e-12)
    assert archive["observed"]["scan"] == obs.SCAN
    assert len(read("temperature")["data_sha256"]) == 8
    assert np.all(np.array(p["integral_hot_cold_ratio"]) * [1, -1] > [1, -1])


def test_dispatch_budget_and_exception_restore():
    with pytest.raises(ValueError):
        ce_dispatch.schedule([0] * 6, "pipeline")
    for k in (6, 12):
        cpu = list(range(k))
        a, b = [ce_dispatch.schedule(cpu, m) for m in ce_dispatch.ORDER[:2]]
        assert a["gas"] == a["crystal"] == cpu
        assert b["gas"] + b["crystal"] == cpu and b["ranks"] == k // 3
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("Linux only")
    before = os.sched_getaffinity(0)
    with pytest.raises(RuntimeError), ce_dispatch.bind([min(before)]):
        assert os.sched_getaffinity(0) == {min(before)}
        raise RuntimeError
    assert os.sched_getaffinity(0) == before
    with pytest.raises(ValueError), ce_dispatch.bind([max(before) + 1]):
        pass


def test_independent_live_scores_and_arms():
    live = read("live")
    assert live["control_sha256"] == th.ce_structure.sha(
        th.HERE / "ce_joint_light_film.json"
    )
    assert live["wall_s"] > max(
        live["through_probes_s"] + [live["optics"]["through_optics_s"]]
    )
    assert [p["q_bohr"] for p in live["mode"]["points"]] == [
        0.0,
        -0.005,
        0.005,
        -0.01,
        0.01,
    ]
    assert live["position"] == read("joint_light_film")["experiment"]
    expected = read("thermal")["predictions"]["16"]["absorption_cm_1"]["native"]
    np.testing.assert_allclose(
        live["thermal"]["absorption_cm_1"]["native"]["total"],
        expected["total"],
        rtol=1e-9,
    )
    for n in (6, 12):
        d = read(f"dispatch{n}")
        assert len(d["source"]["affinity"]) == n
        assert all(d[k] == v for k, v in ce_twin.ratios(d["runs"]).items())
        for r in d["runs"]:
            assert r["schedule"] == ce_dispatch.schedule(
                d["source"]["affinity"], r["method"]
            )
            assert r["ion"]["reference"] == live["optics"]["frame"]["reference"]
            assert r["error"]["bands_cm1"] < 1e-6


def test_joint_feasibility_and_exclusion_certificate():
    from docs.branch_physics import ce_limits

    e = np.array([[90, 190], [110, 210]])
    good = ce_limits.feasible(e, [[1, 2], [1, 2]], [100, 200])
    assert good["feasible"] and good["certificate"] is None
    # Each independent centroid is feasible, but no common site population.
    bad = ce_limits.feasible(e, [[10, 1], [1, 10]], [100, 200])
    assert not bad["feasible"] and min(bad["certificate"]["site_margins"]) > 0
    with pytest.raises(ValueError):
        ce_limits.feasible(e, [[1, 2], [1, 0]], [100, 200])
    assert ce_limits.report()["sites"] == read("limits")["sites"]


def test_thermal_gate_distinguishes_host_response_and_ceramic():
    r = read("thermal")
    assert r["observed"]["hot_over_cold"] == pytest.approx([1.5, 0.6], abs=0.02)
    for size in ("8", "16"):
        a = r["comparison"][size]
        # Total absorption can beat a constant via the dispersive host alone.
        total = a["native"]["scores"]["total"]
        assert total["both"]
        assert (
            total["channels"][1]["mae"]
            < a["cold_electrons"]["scores"]["total"]["channels"][1]["mae"]
        )
        assert (
            total["channels"][1]["mae"]
            < a["cold_phonons"]["scores"]["total"]["channels"][1]["mae"]
        )
        assert total["channels"][0]["mae"] == pytest.approx(
            r["observed"]["constant_mae"][0], abs=2e-5
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Single breathing mode misses Ce absorption at 340 nm",
)
def test_intrinsic_thermal_response_both_channels():
    assert read("thermal")["comparison"]["16"]["native"]["scores"]["ce"]["both"]


def test_score_identity_and_preparation():
    # Keep the ion, site and optical state attached to each displacement series.
    sources = read("transmit_modes")
    old = read("transmit")
    for key, name in (("8", "light_film"), ("16", "joint_light_film")):
        optical = read(name)
        mode = sources["modes"][key]
        for point in mode["points"]:
            assert point["ion_reference"] == optical["frame"]["reference"]
            assert point["radial_sha"] == optical["frame"]["radial_sha"]
        assert old["results"][key]["scan_id"] == optical["experiment"]["scan"]
        assert old["results"][key]["scan_id"] != obs.SCAN
        assert (
            np.max(
                abs(
                    np.subtract(
                        mode["lines_cm1"], optical["prediction"]["thermal"]["lines_cm1"]
                    )
                )
            )
            < 1e-6
        )
        branch = optical["prediction"]["thermal"]["models"]["dynamic"]
        np.testing.assert_allclose(
            branch["f"], mode["f"]["dynamic"], rtol=0, atol=1e-10
        )


def test_same_site_limits_and_series():
    from docs.branch_physics import ce_limits

    rows = read("defect_relax")["scores"]
    archive = read("limits")
    results = ce_limits.report()
    assert results["feasible"] == archive["feasible"]
    data = [rows[k] for k in archive["sites"]]
    e = np.array([r["bands_cm1"] for r in data])
    f = np.array([r["oscillator_strength"] for r in data])
    u = e / np.array(archive["targets_cm1"])
    q = np.array(archive["certificate"]["inequality_weights"])
    assert min(q) >= 0 and q.sum() == pytest.approx(1.0)
    a = ((u - 1.01) * q[:2] + (0.99 - u) * q[2:]) * f / f.max(0)
    margin = a.sum(1)
    np.testing.assert_allclose(
        margin, archive["certificate"]["site_margins"], atol=1e-14, rtol=0
    )
    assert margin.min() > 0


def test_bare_derivative_thermal_replay():
    from docs.branch_physics import ce_hot_dipole

    d = read("hot_dipole")
    mode = read("transmit_modes")["modes"]["16"]
    t = read("joint_light_film")["prediction"]["thermal"]
    s = ce_hot_dipole.partial(t, mode)
    old = d["absorption_cm_1"]["16"]
    for key in ("total", "ce", "dispersion"):
        np.testing.assert_allclose(s[key], old[key], atol=1e-11, rtol=1e-10)
    for i in (0, -1):
        a = ce_transmit.bulk(t, mode, th.T[i], th.NM, ce_per_formula=0.003, ht=True)
        np.testing.assert_allclose(a, s["excess"][i], rtol=1e-10, atol=1e-12)
