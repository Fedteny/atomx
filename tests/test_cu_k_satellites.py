"""Frozen-Cu gates runnable from repository data, with no experiment downloads."""

import json

import numpy as np
import pytest

from scripts import cu_k_satellite_predict as forward
from scripts import cu_k_satellites as model
from scripts import cu_k_validation as val


def test_pinned_inputs_and_seam(tmp_path):
    (xyz, p, d, decay), phases = forward.inputs()
    (sites, old, delta, kappa), (_, triplet, _) = forward.cu.inputs(
        forward.cu.TF_COMPACT
    )
    np.testing.assert_array_equal(xyz, sites)
    for a, b in [(p, old), (d, delta), (decay, kappa), (phases, triplet)]:
        np.testing.assert_array_equal(a[30:], b)
    path = tmp_path / "low.json"
    path.write_bytes(forward.LOW.read_bytes() + b" ")
    with pytest.raises(ValueError, match="phase table"):
        forward.inputs(path)
    for t in ([], [np.nan], [-10], ["293"], [0] * 11):
        with pytest.raises(ValueError):
            forward.predict(t)


def test_full_replay_including_signed_cooling_and_grid_controls():
    report = json.loads((model.D / "report.json").read_text())
    path = model.D / "prediction.csv"
    assert model.sha(path) == report["prediction"]
    saved = np.loadtxt(path, delimiter=",", skiprows=1).reshape(10, 61, 6)
    base, fine = model.spectra()
    p = model.kernel()
    assert p.mean_count == pytest.approx(0.3903920822401963, abs=1e-12)
    assert p.order_tail < 1e-13
    assert p.probability[0] == pytest.approx(0.6767914645567334, abs=1e-12)
    trial, available = model.apply(base, p)
    assert np.min(available) > 0.9 and np.max(available) < 1
    assert np.min(np.diff(available)) >= 0
    np.testing.assert_allclose(saved[:, :, 2], trial, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        saved[:, :, 3], model.apply(base, p, one=True)[0], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        trial[[0, 9]], model.apply(fine, p)[0], atol=0.005, rtol=0
    )
    for col, other, tol in [
        (4, model.kernel(step=0.02), 1e-4),
        (5, model.kernel(bins=64), 0.005),
    ]:
        z = model.apply(base, other)[0]
        np.testing.assert_allclose(z, saved[:, :, col], atol=1e-10, rtol=0)
        np.testing.assert_allclose(z[[0, 9]], trial[[0, 9]], atol=tol, rtol=0)
    np.testing.assert_allclose(
        trial[0] - trial[-1],
        model.apply(base[:1] - base[-1:], p)[0][0],
        atol=1e-11,
        rtol=0,
    )


def test_aps92_against_independent_spline():
    ref = json.loads((model.D / "report.json").read_text())
    tr = val.transfer
    e, mu, _, _ = tr.transmission(tr.checked(tr.XDI, tr.XDI_SHA))
    data = np.loadtxt(model.D / "prediction.csv", delimiter=",", skiprows=1)
    for key, edge in tr.EDGES.items():
        target, _ = tr.independent(e, mu, edge)
        for name, z in [
            ("candidate", data[-61:, 2]),
            ("baseline", val.read("atomx", 8)[-1, :, 6]),
            ("feff", val.read("feff", 5)[-1, :, 4]),
        ]:
            scores = val.score(z, target)
            assert scores == pytest.approx(
                ref["scores"]["aps92_" + key][name], abs=1e-9
            )
        for k in ("R", "high_R"):
            row = ref["scores"]["aps92_" + key]
            assert row["candidate"][k] < row["baseline"][k] < row["feff"][k]


def test_primary_gate_and_recorded_limits():
    ref = json.loads((model.D / "report.json").read_text())
    assert ref["numerical_pass"] and ref["passed"] and len(ref["scores"]) == 15
    for row in ref["scores"].values():
        for k in ("R", "high_R"):
            assert row["candidate"][k] < min(row["baseline"][k], row["feff"][k])
    assert ref["scores"]["cooling"]["candidate"]["high_amplitude"] < 0.75
    assert ref["scores"]["293"]["candidate"]["R"] > ref["scores"]["293"]["one"]["R"]


def test_matched_feff_control_cannot_hide_full_window_reversal():
    from docs.spectra_tier2.satellites import feff_control as aux

    report = json.loads((model.D / "feff_control.json").read_text())
    chi, fine = aux.spectra(report["feff_input"])
    p = model.kernel()
    trial = model.apply(chi, p)[0]
    np.testing.assert_allclose(trial, model.apply(fine, p)[0], rtol=0, atol=0.005)
    scores = report["scores"]
    assert len(scores) == 15
    assert all(
        row["atomx"]["high_R"] < row["candidate"]["high_R"] for row in scores.values()
    )
    assert (
        sum(row["atomx"]["R"] < row["candidate"]["R"] for row in scores.values()) == 7
    )
    assert scores["293"]["candidate"]["R"] < scores["293"]["atomx"]["R"]
    report["feff_input"]["chi"][2][10] += 0.1
    with pytest.raises(ValueError, match="changed"):
        aux.spectra(report["feff_input"])
