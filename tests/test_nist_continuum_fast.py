"""Signed Slater blocks, unequal stacks and measured full-process speed."""

import numpy as np
import pytest

from atomx.methods import pair_transform as pt
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from docs.nist_continuum import coarse, fast, timing
from docs.nist_p0 import compare


def test_independent_blocks_and_recoupling():
    n = 30
    w = prepare_bspline_data(make_knots(n, 7, 0.01, 12.0), n, 7)
    cache = pt.convol.ConvolCache(w)
    rng = np.random.default_rng(851)
    shells = {
        str(i): pt.cp.se._Shell(*rng.normal(0, 0.1, (2, n)), k, -10 + i)
        for i, k in enumerate([-1, -2, 1, -1, 2])
    }
    pairs = [(shells["0"], b) for b in shells.values()]
    for rank in (0, 1, 3):
        got = pt.matrices(pairs, rank, cache)
        for mat, (a, b) in zip(got, pairs, strict=True):
            pp, qq, pq, qp = pt.cp.mbpt.build_slater_rk_bilinear(
                a.p, a.q, b.p, b.q, w, rank, cache=cache, factored=False
            )
            np.testing.assert_allclose(
                mat, np.block([[pp, pq], [qp, qq]]), atol=2e-13, rtol=1e-12
            )
    stacks = {
        k: (*rng.normal(0, 0.1, (2, n, m)), np.arange(m) + 0.01)
        for m, k in enumerate([1, -2, -1, 2, -3], 1)
    }
    for labels in [("0", "2", "3"), tuple(shells)]:
        expected = pt.cp.particles(labels, shells, stacks, cache)
        assert pt.particles(labels, shells, stacks, cache) == pytest.approx(
            expected, abs=1e-11, rel=1e-12
        )
    with pytest.raises(ValueError):
        pt.particles(["0", "0"], shells, stacks, cache)
    with pytest.raises(ValueError):
        pt.matrices(
            pairs,
            1,
            pt.convol.ConvolCache(
                prepare_bspline_data(
                    make_knots(n, 7, 0.01, 12.0), n, 7, kinetic_balance=True
                )
            ),
        )


def test_coarse_projection():
    d = compare.read(fast.HERE / "coarse.json")
    assert max(coarse.replay(d).values()) < 1e-8
    d["checks"]["Zn"]["distances"]["1s1/2"] = 1.0
    with pytest.raises(ValueError):
        coarse.replay(d)


def test_same_hamiltonian_costs():
    d = compare.read(fast.HERE / "fast.json")
    assert timing.summarize(d) == d["summary"]
    d["runs"][1]["load1"][0] = 8.0
    assert not timing.summarize(d)["controlled"]
    d["runs"][2]["states"]["Ar"]["neutral"]["terms_Ha"]["K"]["particle"] += 1e-5
    with pytest.raises(ArithmeticError):
        timing.summarize(d)


@pytest.mark.xfail(strict=True, reason="Tenfold whole 24-state speedup not achieved")
def test_target_speed():
    assert timing.summarize(compare.read(fast.HERE / "fast.json"))["tenfold"]
