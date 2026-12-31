"""Independent magnetic-substate and resolvent anchors for ionic response."""

import numpy as np
import pytest

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.csf_hamiltonian import two_body_angular
from atomx.properties.transitions import ionic_response as ir
from docs.nist_dynamics import ion, score
from docs.nist_p0 import compare


@pytest.mark.parametrize(
    "a,b,c,d,same,equal",
    [
        (1, -2, 2, -3, False, False),
        (-1, -1, -2, -2, True, True),
        (-2, -2, 1, -2, True, False),
        (1, -2, -2, -2, False, True),
        (-1, -4, 1, -3, False, False),
        (-2, 1, 2, -3, False, False),
    ],
)
def test_signed_two_holes(a, b, c, d, same, equal):
    def table(a, b, c, d, sign):
        return {
            r: sign * (r + 1.3)
            for r in ir.mb._allowed_k_range(a, c)
            if r in ir.mb._allowed_k_range(b, d)
        }

    direct = table(a, b, c, d, 1)
    exch = table(a, b, d, c, 1 if same or equal else -0.3)
    out = ir.pair_elements(a, b, c, d, direct, exch, same, equal)
    assert out

    def couple(x, y, j):
        u, v = map(ir.mb.twoj_of_kappa, (x, y))
        for m in range(-u, u + 1, 2):
            n = j - m
            if abs(n) <= v:
                yield (x, m), (y, n), clebsch_gordan(u, m, v, n, j, j)

    for j, v in out.items():
        assert not (same or equal) or j % 4 == 0
        ref = 0
        for i, k, w in couple(a, b, j):
            for l, m, u in couple(c, d, j):
                x = sum(
                    direct[r] * coef for r, coef in two_body_angular(*i, *k, *l, *m)
                )
                y = sum(exch[r] * coef for r, coef in two_body_angular(*i, *k, *m, *l))
                ref += w * u * (x - y)
        assert v == pytest.approx(ref / np.sqrt((1 + same) * (1 + equal)), abs=1e-13)


@pytest.mark.parametrize("k", [-1, 1, 3, -4])
def test_analytic_surface_and_resolvent(k):
    e = np.array([-36000.0, -0.6, 0.35, 0.7, 3.0])
    u = np.array([0.04, 0.08, 0.03, 0.05, 0.16])
    b = ir.op.OpenBlock(k, 7.0, e, np.eye(5), u, 0.0, 0.0, 0.0)
    t = np.array([-0.4, 0.5, 0.35, 0.35])
    v = np.random.default_rng(15).normal(size=(5, 4))
    values = ir.response(b, t, v)
    assert values[0, 1] == 0
    for i, x in enumerate(t):
        f = ir.flux(x, k, 7.0)
        a = v[:, i]
        exact = a @ np.linalg.solve(np.diag(e - x) - f * np.outer(u, u), a) - a[
            0
        ] ** 2 / (e[0] - x)
        np.testing.assert_allclose(
            values[i], [exact.real, 2 * exact.imag], rtol=1e-12, atol=1e-11
        )
    v[:, 2:] = v[:, 2:] @ np.array([[0.6, -0.8], [0.8, 0.6]])
    np.testing.assert_allclose(
        ir.response(b, t, v).sum(axis=0), values.sum(axis=0), rtol=1e-13
    )
    with pytest.raises(ValueError):
        ir.flux(0, k, 7.0)
    with pytest.raises(ValueError):
        ir.rotate(t, np.triu(np.ones((4, 4))))
    # At negative energy the decaying s-wave has P proportional to exp(-pr).
    if k == -1:
        x = t[0]
        p = np.sqrt(-x * (2 + x / ir.C_SQ))
        assert ir.flux(x, -1, 7.0) == pytest.approx(
            (-p - 1 / 7) / (2 + x / ir.C_SQ) + 1 / 14
        )


def test_charge_and_open_replay():
    d = compare.read(ion.OUT)
    assert ion.replay(d["cases"]) == d["report"]
    assert d["report"]["max_mesh_eV"] < 0.01
    f = d["report"]["sums_eV"]["fine"]
    assert abs(f["neutral"]["diag"][0] - f["ion"]["diag"][0]) > 1
    d["cases"]["fine"]["rows"][0]["width"] += 0.001
    with pytest.raises(ArithmeticError):
        ion.replay(d["cases"])


def test_real_lm_intervals():
    d = compare.read(score.TABLE)
    report = score.replay(d)
    assert report["numerical_pass"]
    assert report["extra_eV"]["scores"]["full"]["count"] == 18
    assert report["scores"]["full"]["mae_eV"] == pytest.approx(2.23632229)
    d["observations"]["Ba"]["lines"]["L1M4"]["direct"] -= 0.01
    with pytest.raises(ValueError, match="external"):
        score.replay(d)


@pytest.mark.xfail(strict=True, reason="Ba M1 overshoots in neutral spectator field")
def test_all_lm_improve():
    assert score.replay(compare.read(score.TABLE))["beats_both"]


def test_coupled_open_boundary_dense_and_phase():
    from atomx.properties.transitions import coupled_surface as cs

    rng = np.random.default_rng(1402)
    e = np.array([-0.6, 0.35, 0.7, 3.0])
    radial = [np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(2)]
    blocks = [
        ir.op.OpenBlock(-2, 7.0, e + 0.02 * i, v, v[-1], 0.0, 0.0, 0.0)
        for i, v in enumerate(radial)
    ]
    vertex = rng.normal(size=(4, 2))
    release = np.array([[0.45, 0.087], [0.087, 0.53]])

    def solve(t, w):
        return cs.coupled_response(blocks, np.eye(4), t, w, 2)

    for t in [release, np.diag(release.diagonal()), np.eye(2) * 0.5]:
        h = np.zeros((8, 8), complex)
        for i, b in enumerate(blocks):
            h[i * 4 : (i + 1) * 4, i * 4 : (i + 1) * 4] = (
                b.vectors * b.energies
            ) @ b.vectors.T
        h -= np.kron(t, np.eye(4))
        es, u = np.linalg.eigh(t)
        f = []
        for x in es:
            p, q = ir.op.dirac_coulomb_outgoing(x, -2, 2, 7.0)
            f.append(ir.C * q / p + 1 / 7)
        h[3::4, 3::4] -= (u * f) @ u.T
        v = vertex.T.ravel()
        a = v @ np.linalg.solve(h, v)
        np.testing.assert_allclose(
            solve(t, vertex), [a.real, 2 * a.imag], atol=1e-11, rtol=1e-11
        )
        sign = np.diag([1.0, -1.0])
        np.testing.assert_allclose(
            solve(sign @ t @ sign, vertex @ sign), solve(t, vertex), atol=1e-11
        )
    with pytest.raises(ValueError):
        solve(-release, vertex)
    with pytest.raises(ValueError):
        solve(np.tril(release), vertex)


def test_ba_p_and_f_response():
    from docs.nist_dynamics import coupled

    d = compare.read(coupled.OUT)
    assert coupled.replay(d["cases"]) == d["report"]
    assert d["report"]["max_mesh_eV"] < 0.01
    d["cases"]["base"]["rows"].pop()
    with pytest.raises(ValueError):
        coupled.replay(d["cases"])
