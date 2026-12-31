"""Independent occupancy combinatorics and matched Ca K/L ledger checks."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

from docs.nist_next import ca


@pytest.mark.parametrize("g,q", [(2, 1), (4, 3), (6, 5), (4, 4)])
def test_ensemble_pair_weight(g, q):
    """Count occupied magnetic pairs directly over the one-hole ensemble."""
    basis = list(combinations(range(g), q))
    expected = sum(0 in x and 1 in x for x in basis) / len(basis)
    assert ca.pair_fraction(g, q, g, q, True) == expected
    cross = list(product(basis, combinations(range(6), 5)))
    expected = sum(0 in a and 2 in b for a, b in cross) / len(cross)
    assert ca.pair_fraction(g, q, 6, 5, False) == expected
    if q < g:
        assert ca.pair_fraction(g, q, g, q, True) != (q / g) ** 2


def test_reject_occupancy_or_double_count():
    with pytest.raises(ValueError):
        ca.pair_fraction(2, 3, 2, 1, False)
    with pytest.raises(ValueError):
        ca.pair_fraction(2, 1, 2, 2, True)
    shift = ca.photon(dict(K=9, L2=7, L3=5))
    assert shift == dict(KL2=2, KL3=4, splitting=2, centroid=10 / 3)
    # Any common contribution cancels, even on the L2/L3 splitting.
    assert shift == ca.photon(dict(K=-1, L2=-3, L3=-5))


@pytest.fixture
def archive():
    return ca.compare.read(Path(ca.__file__).with_suffix(".json"))


def test_all_pairs_and_frozen_reference(archive):
    score = ca.summarize(archive)
    assert score == archive["score"]
    assert score["frozen_limit_Ha"] < 1e-9
    assert archive["timing"]["rss_bound_MiB"] <= 8192
    raw = ca.compare.read(ca.kl.HERE / "complete.json")["cases"]
    for name, grids in archive["cases"].items():
        for key, (ns, _l) in ca.complete.SPACES.items():
            group = grids[str(ns)]["parent"]
            neutral = group["neutral"]["models"][key]
            for h in ca.HOLES:
                # Every pair involving the deleted subshell loses 1/g,
                # or 2/g if the deleted shell occurs twice.
                label = ca.kl.LABELS[h]
                deficit = sum(
                    e
                    * k.split("+").count(label)
                    / group["neutral"]["occupation"][label]
                    for k, e in neutral["pairs_Ha"].items()
                )
                assert deficit == pytest.approx(
                    raw[name][key]["terms_Ha"][h]["particle"], abs=1e-9
                )
                cost = score["shifts"][key][name]["holes_eV"][h]
                assert cost["frozen_cost"] == pytest.approx(-ca.EV * deficit, abs=1e-8)
                row = group[h]["models"][key]
                delta = ca.EV * (
                    sum(row["pairs_Ha"].values()) - sum(neutral["pairs_Ha"].values())
                )
                assert cost["relaxed_cost"] == pytest.approx(delta, abs=1e-8)
                assert cost["reorganization"]["all"] == pytest.approx(
                    delta + ca.EV * deficit, abs=1e-8
                )
                if h in ("K", "L2"):
                    assert row["pairs_Ha"][label + "+" + label] == 0
            for line in ca.xes.LINES:
                h = line[1:]
                k = group["K"]["models"][key]["groups_Ha"]["all"]
                p = group[h]["models"][key]["groups_Ha"]["all"]
                old = raw[name][key]["terms_Ha"]
                replacement = ca.EV * (
                    k - p + old["K"]["particle"] - old[h]["particle"]
                )
                assert score["shifts"][key][name]["photon_delta_eV"]["all"][
                    line
                ] == pytest.approx(replacement, abs=1e-8)


def test_reject_modified_archive(archive):
    row = archive["cases"]["Ca"]["200"]["parent"]["K"]
    old = row["occupation"]["1s1/2"]
    row["occupation"]["1s1/2"] = 2
    with pytest.raises(ValueError, match="invalid state"):
        ca.summarize(archive)
    row["occupation"]["1s1/2"] = old
    row["models"]["unclipped"]["pairs_Ha"].popitem()
    with pytest.raises(ValueError, match="pair ledger"):
        ca.summarize(archive)


def test_calcium_control_space_and_chemical_proxy(archive):
    s = ca.summarize(archive)
    assert s["numerical_pass"]
    assert not s["beats"]["NIST"] and not s["beats"]["frozen"]
    assert s["direct_eV"]["Ca"]["KL3"] == 3691.719
    for r in s["changes_eV"].values():
        assert max(abs(d[field]) for d in r.values() for field in ca.FIELDS) < 0.01
    c = s["shifts"]["unclipped"]["Ca"]
    assert c["photon_delta_eV"]["all"]["centroid"] == pytest.approx(
        -0.023042679, abs=1e-7
    )
    assert abs(c["photon_delta_eV"]["with_valence"]["centroid"]) < 0.1
    assert abs(c["photon_delta_eV"]["d_pair"]["centroid"]) < 0.01
    for name in ("Mg", "Ca"):
        for ns in ("160", "200"):
            states = archive["cases"][name][ns]
            for key in ca.HOLES:
                assert ca.VALENCE[name] not in states["stripped"][key]["occupation"]
                assert (
                    sum(states["stripped"][key]["occupation"].values())
                    == ca.xes.PANEL[name][0] - 3
                )
        assert (
            abs(
                s["charge_eV"][name]["160"]["delta"]["centroid"]
                - s["charge_eV"][name]["200"]["delta"]["centroid"]
            )
            < 0.01
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Relaxed doubles leave the Ca K-alpha centroid more than 1 eV too low",
)
def test_ca_common_offset_reduction(archive):
    assert ca.summarize(archive)["ca_accuracy"]


def test_absolute_edge_reconstruction(archive):
    extra = ca.summarize(archive)["extra"]
    refs = extra["reference"]["edges"]
    assert set(refs) == {"K", "L3"}
    assert refs["K"]["vapor_eV"] - refs["L3"]["vapor_eV"] == pytest.approx(
        3694.20, abs=1e-8
    )
    for key, (ns, _) in ca.complete.SPACES.items():
        group = archive["cases"]["Ca"][str(ns)]["parent"]
        out = extra["predictions"][key]
        old = ca.compare.read(ca.kl.HERE / "complete.json")["cases"]["Ca"][key][
            "terms_Ha"
        ]
        for h in ca.HOLES:
            state = group[h]
            assert state["terms_Ha"]["DF"] == state["absolute_Ha"]["DF"]
            e = sum(state["absolute_Ha"].values()) - sum(
                group["neutral"]["absolute_Ha"].values()
            )
            e -= old[h]["closed"] - old[h]["scalar"] + old[h]["open_pv"]
            e += (
                state["models"][key]["groups_Ha"]["all"]
                - group["neutral"]["models"][key]["groups_Ha"]["all"]
            )
            assert e * ca.EV == pytest.approx(out[h]["relaxed_eV"], abs=1e-8)
            if h in refs:
                assert out[h]["relaxed_error_eV"] == pytest.approx(
                    e * ca.EV - refs[h]["vapor_eV"], abs=1e-8
                )
                assert out[h]["within_unc"] == (
                    abs(out[h]["relaxed_error_eV"]) <= refs[h]["unc_eV"]
                )
            else:
                assert "relaxed_error_eV" not in out[h]
        for k in ca.xes.LINES:
            line = out["K"]["relaxed_eV"] - out[k[1:]]["relaxed_eV"]
            assert line == pytest.approx(
                archive["score"]["energies_eV"][key]["Ca"][k], abs=1e-3
            )


def test_valence_ci_closure(archive):
    for ns in ("160", "200"):
        states = archive["cases"]["Ca"][ns]["parent"]
        for h in ca.HOLES:
            c = states[h]["ci"]
            assert (c["J2"], c["parity"]) == ca.breit.HOLES[h]
            assert c["reference_error_Ha"] <= 1e-8
            assert len(c["blocks"]) == 3
            dims = [b["dimension"] for b in c["blocks"]]
            assert all(y > x for x, y in zip(dims[:-1], dims[1:], strict=True))
            lowest = 0.0
            for b in c["blocks"]:
                assert b["lowest_eV"] <= lowest + 1e-9
                lowest = b["lowest_eV"]
                e, w = map(np.array, (b["levels_eV"], b["strength"]))
                assert len(e) == len(w) == b["dimension"]
                assert np.all(np.diff(e) >= 0) and np.all(w >= 0)
                assert abs(w.sum() - 1) < 1e-10
                assert abs(e @ w) < 1e-7
                assert b["root"] == np.argmax(w)
                assert b["residual_Ha"] < 1e-8
    deltas = archive["score"]["extra"]["ci"]
    for ns, results in deltas.items():
        for i, pair in enumerate(results):
            b = {
                h: archive["cases"]["Ca"][ns]["parent"][h]["ci"]["blocks"][i]
                for h in ca.HOLES
            }
            assert pair["photon_delta_eV"] == ca.photon(
                {h: r["shift_eV"] for h, r in b.items()}
            )
            assert pair["identity_pass"] == (
                min(r["weight"] for r in b.values()) >= 0.5
            )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Opposite-signed K and L3 vapor errors each exceed the NIST interval",
)
@pytest.mark.parametrize("hole", ["K", "L3"])
def test_ca_vapor_edges(archive, hole):
    assert ca.summarize(archive)["extra"]["predictions"][ca.MAIN][hole]["within_unc"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Largest Ca L3 reference-CSF weight is 0.433 for two radial d roots",
)
def test_ci_dominant_pole(archive):
    assert ca.summarize(archive)["extra"]["ci"]["200"][1]["identity_pass"]


def test_reject_changed_radiative_or_ci_root(archive):
    row = archive["cases"]["Ca"]["160"]["parent"]["K"]
    value = row["absolute_Ha"]["VP"]
    row["absolute_Ha"]["VP"] += 1e-4
    with pytest.raises(ValueError, match="absolute energy"):
        ca.summarize(archive)
    row["absolute_Ha"]["VP"] = value
    row["ci"]["blocks"][1]["root"] += 1
    with pytest.raises(ValueError, match="CI root"):
        ca.summarize(archive)
