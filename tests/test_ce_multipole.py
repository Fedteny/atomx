"""Raw four-block Coulomb, independent RPA spectrum and fork-offset controls."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from atomx.methods import closed_core_gw as gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from docs.branch_physics import ce_gwfast
from docs.branch_physics import ce_multipole as mp


def grid(balanced=False):
    return DFSolver(
        Z=4, subshells=[Subshell(1, -1, 2.0)], ns=32, ks=7, kinetic_balance=balanced
    ).bsp_data


@pytest.mark.parametrize("k", [0, 3, 11, 22])
def test_duplicate_banks_and_signed_cross_terms(k):
    d = grid()
    native = gw.ConvolCache(d)
    common = mp._CommonGrid(d)
    for key in ("pppp", "pqpq", "qpqp", "qqqq"):
        np.testing.assert_array_equal(
            common.get_rkb(k, key)[0], native.get_rkb(k, key)[0]
        )
        np.testing.assert_array_equal(
            common.get_rkb_t(k, key)[0], native.get_rkb_t(k, key)[0]
        )
    rng = np.random.default_rng(1729 + k)

    def channel(count):
        def wave():
            arr = rng.normal(size=(2, d["ns"], count + 1))
            arr[:, :6] = 0
            return tuple(arr[:, :, 0]), tuple(arr[:, :, 1:])

        anchor, cols = wave()
        return gw._Channels(anchor, tuple(range(count)), rng.normal(size=count), cols)

    holes, ext = [channel(4), channel(2)], [channel(3), channel(1)]
    a, b = ce_gwfast._blocks(native, k, holes, ext)
    got = mp._blocks(common, k, holes, ext)
    for exact, sampled in zip((a, b), got, strict=True):
        np.testing.assert_allclose(sampled, exact, atol=1e-11, rtol=1e-12)
    # Exact cancellation on one transition should annihilate the entire row.
    cancel = gw._Channels(
        (ext[0].anchor[0], -ext[0].anchor[0]),
        ext[0].partners,
        ext[0].angular,
        (ext[0].columns[0],) * 2,
    )
    _, bare = mp._blocks(common, k, holes, [cancel])
    np.testing.assert_array_equal(bare, 0)


def test_mixed_or_different_grids_rejected():
    with pytest.raises(ValueError, match="equal"):
        mp._CommonGrid(grid(True))
    d = grid()
    tp = d["tp"].copy()
    tp[10] = np.nextafter(tp[10], np.inf)
    with pytest.raises(ValueError, match="equal"):
        mp._CommonGrid(dict(d, tp=tp))
    with pytest.raises(ValueError, match="unknown"):
        mp._CommonGrid(d).get_rkb_t(1, "fake")


def test_rank_offsets_and_both_time_orders(monkeypatch):
    # Gapped non-diagonal test. Recover frequencies separately from the doubled
    # symplectic matrix and verify external weights through a resolvent.
    gap = np.array([0.3, 0.5, 0.9])
    k = np.array([[0.13, -0.02, 0.01], [-0.02, 0.19, 0.05], [0.01, 0.05, 0.15]])
    v = np.array([[0.2, -0.1, 0.4], [0.1, 0.05, -0.12], [-0.04, -0.15, 0.11]])
    a = np.diag(gap) + k
    w = np.linalg.eigvals(np.block([[a, k], [-k, -a]]))
    expected = np.sort(w)[3:]
    monkeypatch.setattr(mp, "_blocks", lambda *_: (k.copy(), v.copy()))
    lengths = {"A": 12, "B": 12}
    p, t = mp._share(lengths), mp._share(lengths)
    for x in [*p.values(), *t.values()]:
        x[:] = np.nan
    eps = {1: -1.0, 2: 2.0}

    def leg(partners):
        return gw._Channels((), partners, None, ())

    ext = [("A", leg((1, 2)), 3), ("B", leg((2,)), 6)]
    result = mp._rank((2, [], gap, ext), None, eps, (1,), p, t)
    assert result["moment_error"] < 1e-12
    for key, start, stop in [("A", 3, 9), ("B", 6, 9)]:
        for r in p, t:
            assert np.isnan(r[key][:start]).all() and np.isnan(r[key][stop:]).all()
    root = np.diag(np.sqrt(gap))
    for row, (key, j, partner) in enumerate([("A", 3, 1), ("A", 6, 2), ("B", 6, 2)]):
        freq = (p[key][j : j + 3] - eps[partner]) * (-1 if partner == 1 else 1)
        np.testing.assert_allclose(freq, expected, atol=1e-12, rtol=0)
        # v D^1/2 (D^2 + 2 D^1/2 K D^1/2)^-1 D^1/2 v^T
        static = np.linalg.solve(np.diag(gap**2) + 2 * root @ k @ root, root @ v[row])
        assert t[key][j : j + 3] @ (1 / freq) == pytest.approx(
            v[row] @ root @ static, abs=1e-13, rel=0
        )


@pytest.mark.parametrize(
    ("ns", "workers"), [(True, 1), (50, True), (121, 2), (50, 0), (120, 7)]
)
def test_budget_and_type_guards(ns, workers):
    with pytest.raises(ValueError):
        mp.solve(ns, workers)


@pytest.mark.skipif(sys.platform != "linux", reason="fork benchmark is Linux-only")
def test_live_ce_serial_and_fork():
    # Use a single-thread process even if the pytest runner loaded parallel BLAS.
    code = """
import numpy as np
from docs.branch_physics import ce_multipole as mp,ce_gwfast,ce_speed
x, g, e, baseline=ce_gwfast.solve(50)
for workers in (1,2):
    y,h,d,r=mp.solve(50,workers)
    ce_speed.check_ion(r,baseline)
    np.testing.assert_allclose(e,d,rtol=0,atol=1e-10)
    for key in x:
        np.testing.assert_array_equal(x[key],y[key])
    assert r["workers"]==workers
    assert r["max_moment_relative_error"]<1e-10
    assert sorted(v["rank"] for v in r["ranks"])==[i for i,n in enumerate(r["ph_dimensions"]) if n]
    assert [v["n_ph"] for v in r["ranks"]]==sorted([n for n in r["ph_dimensions"] if n],reverse=True)
    assert 0<r["fields_and_virtual_s"]<r["timing"]["gw_s"]<r["timing"]["wall_s"]
    assert 0<r["rank_wall_s"]<r["timing"]["gw_s"]
"""
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(["src", "."]),
    )
    subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
