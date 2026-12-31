"""Live atomic operators and independent theory anchors for screened diagrams."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import eval_legendre, roots_legendre

from atomx.constants import ALPHA, HARTREE_EV, C
from atomx.corrections.qed import uehling_potential
from atomx.methods import pair_screened as vp
from atomx.methods import pair_screened_nr as nr
from docs.gw_feedback import qed


@pytest.fixture(scope="module")
def archive():
    return json.loads((qed.HERE / "qed.json").read_bytes())


def test_yukawa_multipoles_against_direct_angles():
    r, R = np.array([0.0004, 0.004, 0.02]), np.array([0.001, 0.007, 0.04])
    mu, w = roots_legendre(80)
    d = np.sqrt(r * r + R * R - 2 * np.outer(mu, r * R))
    weights = np.array([(l + 0.5) * w * eval_legendre(l, mu) for l in range(4)])
    omega = -300.0
    v, dv = vp._free(r, R, omega)
    np.testing.assert_allclose(v, weights @ (np.cos(omega * d / C) / d), atol=1e-9)
    np.testing.assert_allclose(dv, weights @ (-np.sin(omega * d / C) / C), atol=1e-14)
    y = vp._yukawa(r, R, np.array([300.0]), np.ones(1))
    np.testing.assert_allclose(y, weights @ (np.exp(-300 * d) / d), atol=1e-9)
    np.testing.assert_allclose(
        vp._photon(r, R, 0, 64), weights @ -uehling_potential(d, 1), atol=1e-8
    )
    with pytest.raises(ValueError, match="threshold"):
        vp._photon(r, R, 2 * C * C, 32)


def test_complete_orbital_and_transfer_derivative_and_phase():
    def solve(field):
        s, ws = vp._bound(18, 100, with_wk=False, field=field)
        return vp._blocks(18, s, ws, 12, 32)

    plus, minus = solve(1), solve(-1)
    s, ws = vp._bound(18, 100, with_wk=False)
    zero = vp._blocks(18, s, ws, 12, 32)
    p = s[2, 1]
    s[2, 1] = replace(p, spinor=-p.spinor, response=-p.response, sea=-p.sea)
    flipped = vp._blocks(18, s, ws, 12, 32)
    for n, b in zero.items():
        fd = (plus[n].exchange - minus[n].exchange) / 2
        np.testing.assert_allclose(fd, b.perturbed + b.derivative, rtol=0, atol=1e-9)
        D = np.diag([-1, 1]) if n == 2 else np.eye(len(b.labels))
        np.testing.assert_allclose(
            flipped[n].total, D @ b.total @ D, rtol=0, atol=1e-14
        )
    assert abs(zero[1].sea_part[0, 0]) > 1e-8
    assert abs(zero[2].derivative[0, 1]) > 1e-10
    assert abs(zero[2].photon[0, 1] - zero[2].static_photon[0, 1]) > 1e-13


def test_scaled_screened_vp(archive):
    # Yerokhin, Patkóš & Pachucki (2022) Table II, jj phase diag(1,-1).
    rows = {
        10: [0.11777, 0.00427, 0.00160, -0.003714],
        18: [0.11713, 0.00431, 0.00159, -0.003607],
        24: [0.1187, 0.00445, 0.00161, -0.003575],
        28: [0.1207, 0.00460, 0.00164, -0.003574],
    }
    b = vp.screened_vp(18, ns=100, radial=12, spectral=40, with_wk=True)
    for z, ref in rows.items():
        rec = next(
            o["result"] for o in archive["vp"] if o["inputs"] == [z, 140, 20, 64, True]
        )
        M = np.array(rec["2"]["scaled"])
        vals = [rec["1"]["scaled"][0][0], M[0, 0], M[1, 1], -M[0, 1]]
        np.testing.assert_allclose(vals, ref, atol=5e-5, rtol=0)
        if z == 18:
            for n, row in b.items():
                np.testing.assert_allclose(
                    row.total / (z * ALPHA) ** 3,
                    rec[str(n)]["scaled"],
                    rtol=0,
                    atol=5e-5,
                )
    with pytest.raises(ValueError):
        vp.screened_vp(3)


def test_bethe_frechet_both_signs_and_repeated_poles():
    gaps = np.array([-0.5, -0.5, 0.7, np.nextafter(0.7, 1.0)])
    v = np.arange(16).reshape(4, 4) / 20
    v = v + v.T

    def transform(t):
        e, u = np.linalg.eigh(np.diag(gaps) + t * v)
        return (u * (e * np.log(2 * abs(e)))) @ u.T

    dt = 1e-5
    fd = (transform(dt) - transform(-dt)) / (2 * dt)
    np.testing.assert_allclose(nr._divided(gaps, gaps) * v, fd, atol=5e-9, rtol=0)


def test_screening_coefficients():
    # 2010 Table III (Bethe log) and 2022 Table V (one-loop two-electron QED).
    s, p, t = [nr.leading(n, m, ns=90) for n, m in [(1, 1), (2, 1), (2, 3)]]
    f = nr.spin(2, ns=90)
    np.testing.assert_allclose(
        [s.bethe, p.bethe, t.bethe],
        [2.98412856, 2.98037647, 2.98037647],
        rtol=0,
        atol=4e-6,
    )
    np.testing.assert_allclose(
        [s.bethe_derivative, p.bethe_derivative, t.bethe_derivative],
        [-0.01229928, 0.01200383, 0.00962797],
        rtol=0,
        atol=4e-6,
    )
    np.testing.assert_allclose(
        [s.a51, p.a51, t.a51, s.a50, p.a50, *(t.a50 + f.fine), f.mixing],
        [
            -0.65955048,
            0.00315846,
            -0.03647876,
            1.6588160,
            -0.0175598,
            0.1062102,
            0.0811929,
            0.0594525,
            0.0119623,
        ],
        rtol=0,
        atol=1e-4,
    )
    assert abs(f.fine @ np.array([1, 3, 5])) < 1e-15
    assert t.pair_contact == 0
    assert abs(s.first_coulomb - 5 / 8) < 1e-10
    assert abs(s.araki_sucher - (4 / 3 - np.log(2)) / (8 * np.pi)) < 1e-15
    with pytest.raises(ValueError):
        nr.leading(1, 3)


def test_shell_convergence_and_projection(archive):
    for row in archive["nr"]:
        for k, p in row["result"].items():
            assert (
                abs(
                    p["moment_derivative"] - 2 * np.pi * p["nuclear_contact_derivative"]
                )
                < 1e-8
            )
            ref = archive["nr"][0]["result"][k]
            assert abs(p["a50"] - ref["a50"]) < 1e-6
            if "spin" in p:
                assert abs(p["spin"]["mixing"] - ref["spin"]["mixing"]) < 1e-7
    for row in archive["ci"].values():
        b, a = row["before"], row["after"]
        delta = row["delta_meV"]
        for key, value in delta.items():
            measured = (np.asarray(a[key]) - b[key]) * HARTREE_EV * 1000
            np.testing.assert_array_equal(value, measured)
        for s in [a, b]:
            # This subtraction is rounded at the absolute-energy scale.
            np.testing.assert_array_max_ulp(
                np.asarray(s["upper"]) - s["ground"], s["omega"], maxulp=1
            )
            assert s["residual"] < 1e-9
            assert min(s["primary_weight"]) > 0.99
            assert np.all(np.diff(s["omega"]) > 0)
            assert all(s["strength"][i] > s["strength"][i - 1] > 0 for i in (1, 3))
        assert abs(a["fsum"] - b["fsum"]) < 1e-6
        for vals in row["projected_norms"]:
            np.testing.assert_allclose(vals, 1.0, rtol=0, atol=1e-8)
    assert archive["external"] == qed.score(archive["ci"])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Exchanged Uehling photon alone further lowers Ar w",
)
def test_projected_photon_ar_experimental_gate(archive):
    row = next(
        r for r in qed.lines.table()["development"] if (r["z"], r["n"]) == (18, 2)
    )
    pred = archive["ci"]["18"]["after"]["omega"][1] * HARTREE_EV
    assert abs(pred - row["target"]) <= row["u"]


def test_uehling_contact_is_removed_once(archive):
    # At Z=5 the first contact approximation must have the same sign,
    # including the interference terms, and approach the resolved VP.
    d = next(x for x in archive["vp"] if x["inputs"][0] == 5)
    q = qed.matched(d, archive["nr"][0]["result"])
    for n, b in q.items():
        assert b["photon_rel"] < 0.01
        assert b["nuclear_rel"] < 0.05
        if n != "1":
            assert b["photon_contact"][0][1] < 0 < b["nuclear_contact"][0][1]
    # Replacing the full VP by its own contact limit must give the
    # leading NR coefficient unchanged for every matrix element.
    fake = {
        n: dict(
            v,
            scaled=(
                np.array(q[n]["photon_contact"]) + q[n]["nuclear_contact"]
            ).tolist(),
        )
        for n, v in d["result"].items()
    }
    check = qed.matched(dict(d, result=fake), archive["nr"][0]["result"])
    for row in check.values():
        np.testing.assert_array_equal(row["leading"], row["matched"])
