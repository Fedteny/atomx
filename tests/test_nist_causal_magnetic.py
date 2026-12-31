"""Both independent orientations of the signed static transverse operator."""

import numpy as np
import pytest

from atomx.angular.clebsch import clebsch_gordan as cg
from atomx.angular.coefficients import twoj_of_kappa as tj
from atomx.methods import mbpt
from atomx.methods import transverse_poles as tp
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from atomx.physics.csf import breit_ci, transverse
from docs.nist_causal import mag_score as score


def explicit(ks, J2, ws, t):
    orbitals = {(i, k): (t[0, i - 1], t[1, i - 1]) for i, k in enumerate(ks, 1)}
    evaluate = transverse.radial_evaluator(orbitals, ws, {k: 0 for k in orbitals})
    z = 0.0
    ja, jb, jc, jd = map(tj, ks)
    for ma in range(-ja, ja + 1, 2):
        for mc in range(-jc, jc + 1, 2):
            if abs(ma) > jb or abs(mc) > jd:
                continue
            labels = [
                (*k, m) for k, m in zip(orbitals, (ma, -ma, mc, -mc), strict=True)
            ]
            v = sum(
                c * evaluate(key)
                for key, c in breit_ci.breit_terms(0, 1, 2, 3, 1.0, labels)
            )
            z += cg(ja, ma, jb, -ma, J2, 0) * cg(jc, mc, jd, -mc, J2, 0) * v
    return z


@pytest.mark.parametrize(
    "ks",
    [
        (-1,) * 4,
        (-1, 1, -1, 1),
        (-1, 1, 1, -1),
        (-1, -2, -1, -2),
        (-1, 1, -2, -1),
        (-1, -1, -2, 1),
        (2, 1, -1, -2),
        (-1, -2, 2, 1),
        (-2, 2, -2, 2),
        (-1, -2, -3, 2),
        (-2, -1, 2, -2),
        (-1, 2, 1, 3),
    ],
)
def test_transverse(ks):
    n = 70
    order = 9
    ws = prepare_bspline_data(
        make_knots(n, order, 0.01, 20.0), n, order, kinetic_balance=False
    )
    x = np.arange(n)
    t = np.stack(
        [
            np.sin(np.pi * x / (n - 1)) ** (i % 3 + 2) * np.cos((i + 1) * x * 0.08)
            for i in range(8)
        ]
    ).reshape(2, 4, n)
    t[:, :, (0, -1)] = 0
    a, b, c, d = ks
    ja, jb, jc, jd = map(tj, ks)
    cache = tp.pp.ProjectionCache(ws)
    shells = {i: tp.cp.se._Shell(t[0, i], t[1, i], k, -1.0) for i, k in enumerate(ks)}
    columns = {
        k: np.stack([t[:, i].ravel() for i in (2, 3) if ks[i] == k], axis=1)
        for k in (c, d)
    }
    tab = {}
    for h in tp._weights(*ks):
        for _, k, w in tp._transforms(
            {(0, 1): [(c, d)]}, shells, columns, h, tp._ordered(cache, h)
        ):
            tp._add(tab, k, w[0, -1])
    stack = {d: (t[0, 3, :, None], t[1, 3, :, None], np.zeros(1))}
    _, hole = tp._hole_tables(
        shells[2], [shells[0], shells[1]], stack, cache, lambda h: tp._ordered(cache, h)
    )
    for j in range(max(abs(ja - jb), abs(jc - jd)), min(ja + jb, jc + jd) + 1, 2):
        z = explicit(ks, j, ws, t)
        for reduced in (tab, hole.get((0, 1, d), {})):
            y = mbpt._recouple_table(ja, jb, jc, jd, j, reduced)
            np.testing.assert_allclose(y, z, atol=1e-8, rtol=0)


def test_magnetic_replay():
    d = score.compare.read(score.OUT)
    assert d["sources"] == score.sources()
    r = score.report(d["cases"])
    assert d["report"] == r
    for case in r["difference_eV"].values():
        assert (
            max(abs(v) for row in case["drift"].values() for v in row.values()) < 0.01
        )
    s = r["summary"]
    for key in ("mae_eV", "max_eV", "split_mae_eV", "centroid_mae_eV"):
        assert s["C+B"][key] < s["C"][key]


@pytest.mark.xfail(strict=True, reason="Yb and Hg still miss the measured centroid")
def test_better_than_theory():
    d = score.compare.read(score.OUT)["report"]["summary"]
    assert all(
        d["C+B"][key] < d["theory"][key]
        for key in ("mae_eV", "max_eV", "split_mae_eV", "centroid_mae_eV")
    )
