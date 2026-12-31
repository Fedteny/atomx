"""Signed, complete radial and angular comparisons for streamed removal poles."""

import numpy as np
import pytest

from atomx.methods import projected_poles as pp
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from docs.nist_p0 import compare
from docs.nist_poles import fast


def grid(n=30, order=7, kb=False):
    return prepare_bspline_data(
        make_knots(n, order, 0.01, 12.0), n, order, kinetic_balance=kb
    )


@pytest.mark.parametrize("order,n,rank", [(4, 19, 0), (7, 24, 2), (11, 35, 5)])
def test_prefix_suffix_cell_and_orbital_products(order, n, rank):
    w = grid(n, order)
    ref = pp.convol.ConvolCache(w)
    c = pp.ProjectionCache(w)
    bank = ref.get_coulomb_factors(rank)
    for got, exp in zip(c.get_coulomb_factors(rank), bank, strict=True):
        np.testing.assert_allclose(got, exp, atol=2e-15, rtol=1e-13)
    # A local release must preserve the reference bank and reloaded values.
    c.release_shared_banks()
    assert ref.get_coulomb_factors(rank) is bank
    rng = np.random.default_rng(328)
    p, q = rng.normal(size=(2, 3, n))
    for mode, x, y in (("qqqq", q, q), ("pppp", p, p), ("qpqp", q, p), ("pqpq", p, q)):
        for weights in (np.array([1.0, 0.0, -0.4]), np.array([-1.0, 1e-15, 0.4])):
            args = rank, mode, x, y, weights
            got = c.exchange_from_orbitals(*args)
            expected = ref.exchange_from_orbitals(*args)
            np.testing.assert_allclose(got, expected, atol=3e-13, rtol=2e-12)
    assert c.full_strip(rank) is c.full_strip(rank)


def random_space():
    w = grid()
    n = w["ns"]
    rng = np.random.default_rng(481)
    shells = {
        str(i): pp.pt.cp.se._Shell(*rng.normal(0, 0.1, (2, n)), k, -10.0 + i)
        for i, k in enumerate([-1, 1, -2, -1, 2, -3])
    }
    stacks = {
        k: (*rng.normal(0, 0.1, (2, n, m)), np.arange(m, dtype=float) + 0.01)
        for m, k in enumerate([1, -2, -1, 2, -3, 3, -4], 1)
    }
    return w, shells, stacks


def test_oriented_tables_against_full_tensor_on_distinct_legs():
    w, shells, stacks = random_space()
    ref = pp.convol.ConvolCache(w)
    columns = {
        k: np.ascontiguousarray(np.vstack((p, q))) for k, (p, q, e) in stacks.items()
    }
    jobs = {("0", "1"): {-1: [2, -3], -2: [-2]}, ("3", "0"): {2: [-2]}}
    for (a, b, r, s), mat in pp._rank_tables(
        jobs, shells, columns, 3, pp.ProjectionCache(w)
    ):
        left, right = shells[a], shells[b]
        ll, ss, ls, sl = pp.pt.cp.mbpt.build_slater_rk_bilinear(
            left.p, left.q, right.p, right.q, w, 3, cache=ref, factored=False
        )
        expected = columns[r].T @ np.block([[ll, ls], [sl, ss]]) @ columns[s]
        np.testing.assert_allclose(mat, expected, atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("labels", [("2",), ("0", "2"), ("0", "1", "2", "3", "4", "5")])
def test_signed_channels_and_self_pairs(labels):
    w, shells, stacks = random_space()
    ref = pp.convol.ConvolCache(w)
    expected = pp.pt.cp.particles(labels, shells, stacks, ref)
    got = pp.particles(labels, shells, stacks, pp.ProjectionCache(w))
    assert got == pytest.approx(expected, abs=1e-14, rel=2e-12)


def test_reject_grid_aliases_and_negative_gaps():
    w, shells, stacks = random_space()
    with pytest.raises(ValueError):
        pp.ProjectionCache(grid(kb=True))
    w2 = w | {"bsp_q": -w["bsp_q"]}
    with pytest.raises(ValueError):
        pp.ProjectionCache(w2)
    c = pp.ProjectionCache(w)
    with pytest.raises(ValueError):
        pp.particles(("0", "0"), shells, stacks, c)
    with pytest.raises(ValueError):
        pp.particles(("0",), shells, stacks, pp.convol.ConvolCache(w))
    stacks[-1][2][0] = -100.0
    with pytest.raises(ValueError, match="gap"):
        pp.particles(("0",), shells, stacks, c)


def test_live_public_entry_and_stationarity():
    r, _ = fast.previous.solve("Ne", "neutral")
    nuclear = r._nuclear_potential
    old, sizes, _ = pp.pt.removal_poles(r, fast.LABELS, lmax=2)
    new, blocks, gram = pp.removal_poles(r, fast.LABELS, lmax=2)
    assert r._nuclear_potential is nuclear
    assert sizes == blocks and gram < 1e-7
    for label in fast.LABELS:
        assert vars(new[label]) == pytest.approx(vars(old[label]), abs=1e-9, rel=1e-11)
    with pytest.raises(ValueError):
        pp.virtual_basis(r, 2, pp.ProjectionCache(grid()))
    pp.convol.ConvolCache(r._bsp_data).release_shared_banks()


@pytest.mark.parametrize("name", ["fast", "retest"])
def test_abba_contract(name):
    data = compare.read(fast.HERE / f"{name}.json")
    assert fast.replay(data) == data["summary"]
    with pytest.raises(ValueError):
        data["runs"][1]["states"]["Kr"]["neutral"]["spinor_sha256"] = "0" * 64
        fast.replay(data)
    data = compare.read(fast.HERE / f"{name}.json")
    data["runs"][0]["load1"][0] = 8
    assert not fast.replay(data)["controlled"]


@pytest.mark.xfail(
    strict=True, reason="No 10x full-panel acceleration at fixed accuracy"
)
def test_joint_tenfold():
    assert all(
        fast.replay(compare.read(fast.HERE / f"{name}.json"))["tenfold"]
        for name in ("fast", "retest")
    )
