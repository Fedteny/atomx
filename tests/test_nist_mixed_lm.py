"""Vacancy signs, spectroscopic identities and fail-closed independent panels."""

from copy import deepcopy

import pytest

from atomx.constants import HARTREE_EV
from docs.nist_mixed import lm
from docs.nist_p0 import compare
from docs.nist_response import ref


@pytest.fixture(scope="module")
def record():
    return compare.read(lm.HERE / "lm.json")


def test_lm_splittings_and_shared_levels(record):
    rep = lm.replay(record)
    assert len(rep["predicted_eV"]) == 5
    for n, p in rep["predicted_eV"].items():
        assert all(p["atomx"][k] > 0 for k in lm.LINES)
        for line in lm.LINES:
            terms = p["components_eV"]
            inc = (
                sum(terms[k][line] for k in ("closed", "open_pv", "particle"))
                - terms["scalar"][line]
            )
            assert p["atomx"][line] == pytest.approx(p["bare"][line] + inc, abs=1e-10)
        for c in lm.CYCLES:
            assert abs(rep["cycles_eV"][n][c]["atomx"]) < 2e-8
    assert sum(len(v["lines"]) for v in record["observations"].values()) == 20


def test_independent_hole_pair_ledger(record):
    kl = compare.read(ref.FROZEN)["cases"]
    km = compare.read(lm.KM)["cases"]
    for n, row in record["cases"].items():
        levels = {}
        for h in ("L1", "M1", "L2", "L3", "M2", "M3"):
            if h.endswith("1"):
                ledger = row
            elif h.startswith("M"):
                ledger = km[n]
            else:
                ledger = {k: {"result": v} for k, v in kl[n].items()}
            d = ledger["h120"]["result"][h]
            v = ledger["v200"]["result"]["partial"]["11"]["terms_Ha"][h]
            one = d["terms_Ha"]
            e = one["DF"] + one["VP"] + d["shabaev_Ha"] + d["wk_Ha"]
            e += one["Breit"] + d["finite_Ha"] - d["static_Ha"]
            e += d["delta_Ha"]["nms"] + d["delta_Ha"]["sms"]
            levels[h] = e + v["scalar"] - v["closed"] - v["particle"] - v["open_pv"]
        p = record["report"]["predicted_eV"][n]["atomx"]
        for line in lm.LINES:
            assert p[line] == pytest.approx(
                (levels[line[:2]] - levels[line[2:]]) * HARTREE_EV, abs=2e-8, rel=0
            )


@pytest.mark.parametrize(
    "bad",
    [
        "ref",
        "blend",
        "theory",
        "mask",
        "csf",
        "occupation",
        "nucleus",
        "branch",
        "gram",
        "stale",
        "input",
        "time",
        "residual",
        "missing",
    ],
)
def test_lm_identity_is_not_a_line_label(record, bad):
    d = deepcopy(record)
    row = d["cases"]["Xe"]
    obs = d["observations"]["Xe"]["lines"]
    vacancy = row["h160"]["result"]["L1"]
    neutral = row["v200"]["result"]
    if bad == "ref":
        obs["L1M2"]["ref"] = "1d"
    if bad == "blend":
        obs["L1M3"]["blend"] = "merged"
    if bad == "theory":
        obs["L2M1"]["theory_unc_eV"] += 1
    if bad == "mask":
        d["observations"].pop("Sr")
    if bad == "csf":
        vacancy["parity"] = -1
    if bad == "occupation":
        vacancy["occupation"]["1s1/2"] = 1
    if bad == "nucleus":
        vacancy["nucleus"]["requested_mass_number"] += 1
    if bad == "branch":
        neutral["partial"]["10"]["counts"].pop("-1")
    if bad == "gram":
        neutral["partial"]["11"]["gram"] = 0.5
    if bad == "stale":
        d["sources"].clear()
    if bad == "input":
        neutral["spinor_sha256"] = "0" * 64
    if bad == "time":
        row["v160"]["wall_s"] = float("nan")
    if bad == "residual":
        vacancy["residual"] = 0.02
    if bad == "missing":
        row.pop("h120")
    with pytest.raises(ValueError):
        lm.replay(d)


@pytest.fixture(scope="module")
def channels():
    return compare.read(lm.HERE / "pv.json")


def test_separate_ba_threshold_and_absolute_lines(record, channels):
    from docs.nist_mixed import channel

    result = channel.replay(channels)
    assert result["key"] == "3p3/2 4p1/2 2"
    assert result["fraction"] == pytest.approx(0.88734431, abs=1e-7)
    p = record["report"]["predicted_eV"]["Ba"]
    for k, v in result["equal"]["200"]["lines_eV"].items():
        assert v == pytest.approx(p["atomx"][k], abs=1e-9)
        assert result["equal_steps"]["160-200"]["delta_eV"][k] == pytest.approx(
            -p["changes_eV"]["radial"][k], abs=1e-9
        )
    for series in ["equal_steps", "unequal_steps"]:
        for step in result[series].values():
            assert abs(step["delta_eV"]["L"]) < 0.01


@pytest.mark.parametrize(
    "bad", ["partial", "width", "grid", "neutral", "sign", "threshold"]
)
def test_channel_drift(channels, bad):
    from docs.nist_mixed import channel

    d = deepcopy(channels)
    r = d["rows"]
    a = r["pv200"]["rows"][d["report"]["key"]]
    if bad == "partial":
        a["bound_eV"] += 0.01
    if bad == "width":
        a["width_eV"] *= 0.1
    if bad == "grid":
        r["kb160"]["counts"]["-1"] += 1
    if bad == "neutral":
        r["kb260"]["eps_Ha"]["2p1/2"] += 0.1
    if bad == "sign":
        r["full320"]["terms_Ha"]["L2"]["open_pv"] *= -1
    if bad == "threshold":
        a["threshold_eV"] *= 2
    with pytest.raises(ValueError):
        channel.replay(d)


@pytest.mark.xfail(strict=True, reason="Ba M1 radial drift of 91.73 meV")
def test_all_lm_states_resolved(record):
    assert lm.replay(record)["numerical_pass"]


@pytest.mark.xfail(
    strict=True, reason="20-line MAE 0.824 eV vs SRD 128 Theory 0.658 eV"
)
def test_absolute_lm(record):
    scores = lm.replay(record)["scores"]
    assert scores["atomx"]["mae_eV"] < scores["NIST"]["mae_eV"]


@pytest.mark.xfail(
    strict=True,
    reason="Xe M interval loop +0.67 eV vs four uncertainties totaling 0.30 eV",
)
def test_lm_experimental_cycles(record):
    assert all(
        d["compatible"]
        for row in lm.replay(record)["cycles_eV"].values()
        for d in row.values()
    )


@pytest.mark.xfail(
    strict=True,
    reason="Ba unequal orders still shift both branches by more than 41 meV",
)
def test_unequal_order_stability(channels):
    from docs.nist_mixed import channel

    assert all(
        step["passed"] for step in channel.replay(channels)["unequal_steps"].values()
    )


def test_spectral_grid_must_bracket_channel(channels):
    from docs.nist_mixed import channel

    for k in ("threshold_Ha", "neighbors_Ha"):
        data = deepcopy(channels)
        row = data["rows"]["kb200"]["near"]["2"]
        row[k] = 1234.0 if k == "threshold_Ha" else list(range(8))
        with pytest.raises(ValueError, match="ladder"):
            channel.replay(data)
