"""Offline Cu K 10 K holdout. No external scan, HyperXAS or FEFF10 is needed."""

import json

import numpy as np
import pytest

from scripts import cu_k_heldout as held


def test_scan_and_energy_zero_are_fixed(tmp_path):
    e, mu = held.scan()
    np.testing.assert_array_equal([e[0], e[-1], mu[0]], [8786.204, 11362.47, 1.013661])
    assert e[np.argmax(np.gradient(mu, e))] == 8977.58
    assert 8980 not in e and e[np.argmin(abs(e - 8980))] == 8980.009
    path = tmp_path / "other.xdi"
    path.write_bytes(held.XDI.read_bytes().replace(b"10 K", b"11 K"))
    with pytest.raises(ValueError, match="changed input"):
        held.scan(path)
    obs = json.loads((held.HERE / "frozen.json").read_text())["targets"]["derivative"]
    with pytest.raises(ArithmeticError, match="spline"):
        held.check_target(
            e, mu, 8977.58, np.array(obs["k2chi"])[::-1], obs["edge_step"]
        )


def test_temperature_and_path_coverage():
    data = json.loads((held.HERE / "frozen.json").read_text())
    assert data["protocol"] == held.PROTOCOL_SHA
    assert data["scan"] == held.XDI_SHA
    assert data["max_residual"] < 1e-9
    assert data["max_abs_chi_11K_vs_archive"] == [0, 0]
    for t in ["10", "11"]:
        parts = data["feff"]["batches"][t]
        assert [(p["first"], p["count"]) for p in parts] == [(1, 1200), (1201, 1159)]
    a = held.sat.spectra()[0][0]
    source = held.feff_control.HERE / "feff_control.json"
    f = held.feff_control.spectra(json.loads(source.read_text())["feff_input"])[0][0]
    assert held.val.series.T[0] == 11
    for i, (name, old) in enumerate((("atomx", a), ("feff", f))):
        err = np.max(abs(np.asarray(data["chi_10K"][name]) - old))
        assert err > 0 and err == data["max_abs_chi_10K_vs_11K"][i]


def test_replay_scores_and_signed_delta():
    expected = json.loads((held.HERE / "report.json").read_text())
    targets, curves = held.inputs()
    assert set(targets) == {"derivative", "nearest_header"}
    k = held.K
    for name, y in targets.items():
        result = held.evaluate(y, curves)
        frozen = expected["cases"][name]
        for label, scores in result["scores"].items():
            assert scores == pytest.approx(frozen["scores"][label], abs=1e-11, rel=0)
        assert result["vs_native"] and result["both_native"]
        assert result["same_kernel"] == (name == "derivative")
        delta = (k**2 * curves["atomx_kernel"] - y) ** 2 - (
            k**2 * curves["feff_kernel"] - y
        ) ** 2
        for window, sl in (
            ("3_to_5", slice(0, 20)),
            ("5_to_7", slice(20, 40)),
            ("7_to_9", slice(40, None)),
        ):
            term = result["signed_full_R"][window]
            assert term == pytest.approx(
                frozen["signed_full_R"][window], abs=1e-11, rel=0
            )
            direct = delta[sl].sum() / (y @ y)
            assert term["delta_amplitude"] + term["delta_angle"] == pytest.approx(
                direct, abs=1e-12, rel=0
            )
        high = result["scores"]["atomx_kernel"], result["scores"]["feff_kernel"]
        assert high[0]["high_R"] < high[1]["high_R"]
        assert high[0]["high_pearson_r"] > high[1]["high_pearson_r"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="10 K header-nearest, same kernel, full R 0.085911 vs 0.079312 and r 0.975456 vs 0.975496",
)
def test_same_kernel_both_windows_at_both_references():
    assert held.run()["passed"]
