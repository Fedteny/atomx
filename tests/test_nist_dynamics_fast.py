"""Occupation-specific gradients, batched positive and negative branch updates."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from atomx.methods.shared_df import EqualGridCache, SharedDF
from atomx.numerics.bspline.convol import ConvolCache
from docs.nist_dynamics import fast, timing
from docs.nist_p0 import compare


def setup(hole):
    z, m, c = fast.xes.PANEL["Kr"]
    sh = [
        replace(
            s,
            occupation=s.occupation
            - int((s.n, s.kappa) == fast.seed.ke._HOLES.get(hole)),
        )
        for s in fast.seed.ke._parent(z, c)
    ]
    return SharedDF(z, sh, m, ns=40, corrections=False)


@pytest.mark.parametrize("h", ["neutral", "K", "L2", "L3"])
def test_action_and_stationary_couplings(h):
    a = setup(h)
    # Unrelated signed test orbitals well off stationarity, in the native S metric.
    rng = np.random.default_rng(1471)

    def random():
        return np.pad(rng.normal(size=a.ns - 3), (1, 2))

    raw = {
        k: [(random(), 0.04 * random(), a.subshells[i].occupation) for i in ids]
        for k, ids in a.groups.items()
    }
    a._orthonormalize_orbitals(
        raw, {k: s for k, (_, s) in a._energy_h0_matrices.items()}
    )
    a.seed_orbitals = raw
    x = a._initial()
    field = a._snapshot(x, dense=True)
    y = a._snapshot(x, dense=False)
    a._convol_cache = ConvolCache(a.bsp_data)
    a._precompute_angular_coefficients(
        [(s, s.kappa, a.groups[s.kappa].index(i)) for i, s in enumerate(a.subshells)]
    )
    for k, ids in a.groups.items():
        h0, s = a._energy_h0_matrices[k]
        u = x[:, ids]
        np.testing.assert_allclose(field[k] @ u, y[:, ids], atol=1e-10, rtol=1e-12)
        target = []
        for i in ids:
            pp, qq, pq, qp = a._build_hf_matrix_dbsr(i, raw)
            target.append((h0 + np.block([[pp, pq], [qp, qq]])) @ x[:, i])
        target = np.column_stack(target)
        diff = y[:, ids] - target
        # Physical gradient perpendicular to all occupied columns.
        np.testing.assert_allclose(diff - (s @ u) @ (u.T @ diff), 0, atol=1e-10)
        if ids[0] == a.hole:
            proj = u.T @ target
            g = 2 * abs(k)
            expected = g * proj[0, 1:] - (g - 1) * proj[1:, 0]
            np.testing.assert_allclose((u.T @ y[:, ids])[1:, 0], expected, atol=1e-10)
            # E(theta)-E(-theta) for h'=cos(theta)h-sin(theta)c.
            for j in range(1, len(ids)):
                terms = []
                for angle in [0.08, -0.08]:
                    rot = deepcopy(raw)
                    c, v = np.cos(angle), np.sin(angle)
                    block = u[:, [0, j]] @ np.array([[c, v], [-v, c]])
                    for b, i in enumerate([0, j]):
                        rot[k][i] = (*np.split(block[:, b], 2), raw[k][i][2])
                    terms.append(a._compute_total_energy(rot)[0])
                assert (terms[0] - terms[1]) / (2 * np.sin(0.16)) == pytest.approx(
                    expected[j - 1], abs=1e-8
                )


def test_invalid_spaces():
    a = setup("K")
    with pytest.raises(ValueError, match="seed"):
        a.solve()
    with pytest.raises(ValueError, match="strict"):
        a.solve(tol=1e-4)
    with pytest.raises(ValueError, match="identical"):
        EqualGridCache(a.bsp_data | {"tp": a.bsp_data["tp"] + 0.001})
    z, m, c = fast.xes.PANEL["Kr"]
    with pytest.raises(ValueError, match="vacancy"):
        SharedDF(
            z,
            [replace(s, occupation=1) for s in fast.seed.ke._parent(z, c)],
            m,
            ns=40,
            corrections=False,
        )


def test_kl_solve_and_replay():
    d = compare.read(fast.HERE / "fast.json")
    assert timing.summarize(d) == d["summary"]
    r, row = fast.solve("Ne", "L3")
    assert r.converged and row["state"]["relative_equation_residual"] < 1e-10
    e, _ = fast.old.verify_hole("Ne", "L3", row["state"], row["op"])
    assert np.isfinite(e)
    d["runs"][0]["load1"] = [9.0, 9.0]
    assert not timing.summarize(d)["controlled"]
    d["verification"]["states"]["Ne"]["L2"]["distances"]["2p1/2"] = 1e-3
    with pytest.raises(ValueError):
        timing.summarize(d)


@pytest.mark.xfail(strict=True, reason="retained full positive branch still dominates")
def test_whole_panel_tenfold():
    assert timing.summarize(compare.read(fast.HERE / "fast.json"))["tenfold"]


def test_repeat_and_heavier_stations():
    from docs.nist_dynamics import heavy, stationary

    first = compare.read(fast.HERE / "fast.json")
    repeat = compare.read(fast.HERE / "retest.json")
    assert timing.summarize(repeat) == repeat["summary"]
    assert first["verification"] == repeat["verification"]
    assert all(d["summary"]["controlled"] for d in (first, repeat))
    d = compare.read(heavy.OUT)
    assert heavy.replay(d) == d["report"]
    assert max(v["photon_eV"] for v in d["report"]["drift"].values()) < 1e-6
    tight = compare.read(stationary.OUT)
    assert stationary.replay(tight) == tight["report"]
    assert tight["report"]["passed"]
    tight["states"]["Sr"]["K"]["shared_sha256"] = "not the same spinor"
    with pytest.raises(ValueError):
        stationary.replay(tight)


@pytest.mark.xfail(strict=True, reason="archived Sr L2 orbital differs by 1.37e-8 Ha")
def test_original_heavy_ledger():
    from docs.nist_dynamics import heavy

    assert heavy.replay(compare.read(heavy.OUT))["passed"]
