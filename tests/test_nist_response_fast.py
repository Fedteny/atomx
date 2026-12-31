"""Frozen branch and independent signed radial controls for compact removal poles."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from atomx.methods import compact_poles as cp
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from atomx.numerics.bspline.radial_seed import project_guess
from docs.nist_p0 import compare, kl
from docs.nist_response import fast, timing


def grid(kb=False, ns=24, radius=15.0):
    return prepare_bspline_data(
        make_knots(ns, 7, 0.01, radius), ns, 7, kinetic_balance=kb
    )


@pytest.mark.parametrize("kb", [False, True])
def test_signed_mixed_tables_and_unordered_pairs(kb):
    ws = grid(kb)
    rng = np.random.default_rng(823)
    cache = cp.convol.ConvolCache(ws)

    def pq(count):
        p, q = rng.normal(0, 0.1, size=(2, ws["ns"], count))
        p[ws["nsp"] :] = 0
        return p, q

    shells = [
        cp.se._Shell(*(v[:, 0] for v in pq(1)), k, -3 + i / 4)
        for i, k in enumerate([-1, 1, -2, 2])
    ]
    stacks = {
        k: (*pq(m), np.arange(m, dtype=float) + 0.3)
        for m, k in enumerate([1, -2, -1, 2, -3], 1)
    }
    columns = {k: np.vstack(v[:2]) for k, v in stacks.items()}
    for a in shells:
        old = cp.se._tables(a, shells, stacks, ws, cache)
        fields = cp._channels(a, shells, stacks, cache)
        offset = 0
        for r, (_, _, e) in stacks.items():
            for (ib, k, rr), row in fields.items():
                if r == rr:
                    for ic in range(len(shells)):
                        values = old[ic, k][ib, offset : offset + len(e)]
                        np.testing.assert_allclose(
                            row[ic], values, rtol=1e-11, atol=1e-13
                        )
            offset += len(e)
        for b in shells:
            expected = cp.mbpt._mbpt2_pair_contribution(
                a.p,
                a.q,
                a.e,
                a.k,
                b.p,
                b.q,
                b.e,
                b.k,
                stacks,
                list(stacks),
                ws,
                cache,
                multipole_max=None,
                same_ab=False,
            )
            assert expected < 0
            for first, second in ((a, b), (b, a)):
                assert cp._particle_pair(
                    first, second, stacks, columns, cache
                ) == pytest.approx(expected, rel=1e-11, abs=1e-13)


@pytest.mark.parametrize("kb", [False, True])
def test_metric_projection_preserves_boundaries_and_order(kb):
    ws = grid(kb)
    rng = np.random.default_rng(425)
    block = []
    for n in [1, 2]:
        p, q = rng.normal(size=(2, ws["ns"]))
        p[0] = q[0] = 0
        p[ws["nsp"] - 2 :] = q[ws["nsq"] - 2 :] = 0
        block.append((p, q, n))
    result = SimpleNamespace(converged=True, _bsp_data=ws, orbitals_raw={-1: block})
    proj = project_guess(result, ws)
    assert [v[2] for v in proj[-1]] == [1, 2]
    for i, (p, q, _) in enumerate(proj[-1]):
        assert p[0] == q[0] == 0
        assert not np.any(p[ws["nsp"] - 2 :]) and not np.any(q[ws["nsq"] - 2 :])
        original = np.column_stack([np.r_[a, b] for a, b, _ in block[: i + 1]])
        coeff = np.linalg.lstsq(original, np.r_[p, q], rcond=None)[0]
        assert coeff[-1] > 0
        np.testing.assert_allclose(original @ coeff, np.r_[p, q], atol=1e-11)
    result.orbitals_raw = proj
    for old, new in zip(proj[-1], project_guess(result, ws)[-1], strict=True):
        np.testing.assert_allclose(old[:2], new[:2], atol=1e-11)
    with pytest.raises(ValueError, match="interval"):
        project_guess(result, grid(kb, radius=17))
    result.converged = False
    with pytest.raises(ValueError, match="converged"):
        project_guess(result, ws)


def test_neon_complete_reference():
    r = kl.neutral("Ne", 80)
    poles, counts, gram = cp.removal_poles(r, fast.LABELS, lmax=2)
    old, sizes, err = cp.se.removal_poles(
        r, fast.LABELS, lmax=2, ceiling=np.finfo(float).max
    )
    assert sizes == counts and max(gram, err) < 1e-7
    for h in fast.LABELS:
        assert asdict(poles[h]) == pytest.approx(asdict(old[h]), abs=1e-11, rel=1e-10)
    assert poles["1s1/2"].channels == 13 and poles["1s1/2"].width > 0
    for label in ("2p1/2", "2p3/2"):
        assert poles[label].channels == 0 and poles[label].width == 0
    with pytest.raises(ValueError):
        cp.removal_poles(r, fast.LABELS, lmax=-1)


@pytest.fixture(scope="module")
def archive():
    return compare.read(fast.HERE / "fast.json")


def test_load_and_physical_replay(archive):
    report = timing.summarize(archive)
    assert report == archive["report"]
    assert report["end_to_end"]["seconds"] == [47.33, 35.8, 35.67, 46.99]
    for run in archive["abba"]:
        assert run["result"]["metrics"]["mae_eV"] == pytest.approx(
            0.39120443963, abs=1e-10
        )


@pytest.mark.parametrize(
    "error",
    [
        "hole",
        "seed",
        "load",
        "channels",
        "kr",
        "profile",
        "photon",
        "score",
        "source",
        "occupation",
    ],
)
def test_reject_timing_mismatch(archive, error):
    d = deepcopy(archive)
    trial = d["abba"][1]
    result = trial["result"]
    ca = result["states"]["Ca"]
    if error == "hole":
        ca["holes"]["K"]["spinor_sha256"] = "0" * 64
    if error == "seed":
        ca["neutral"]["spinor_sha256"] = d["reference"]["Ca"]["prior"]
    if error == "load":
        trial["load1"][-1] = 8
    if error == "channels":
        ca["neutral"]["terms_Ha"]["L3"]["channels"] -= 1
    if error == "kr":
        d["pairs"]["result"]["runs"][2]["particle_Ha"]["1s1/2"] *= -1
    if error == "profile":
        d["reference"]["Kr"]["orbitals"]["1s1/2"]["distance"] = 1e-3
    if error == "photon":
        result["predictions_eV"]["Ne"]["KL2"] += 0.1
    if error == "score":
        result["metrics"]["mae_eV"] = 0
    if error == "source":
        d["sources"].clear()
    if error == "occupation":
        d["reference"]["Ca"]["orbitals"].pop("1s1/2")
    with pytest.raises(ValueError):
        timing.summarize(d)
