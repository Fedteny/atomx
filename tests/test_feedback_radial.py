"""Independent small-space oracles and radial convergence of He-like ions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from atomx.constants import HARTREE_EV
from atomx.methods import pair_refinement as nr
from docs.gw_dyson.observations import HE_ALPHA, HE_F
from docs.gw_feedback import radial, radial_score

pair, pr = nr.pair, nr.pr


@pytest.fixture(scope="module")
def small():
    r = radial.parent(18, 60)
    f = pair.gw.reference(r, lmax=2)
    gr = f.cache.bsp_data["gr"]
    potential = pair.gw.projected_poles.SampledNuclearPotential(
        gr, np.array([r._nuclear_potential(t) for t in gr.flat]).reshape(gr.shape)
    )
    try:
        yield r, f, potential
    finally:
        f.cache.release_shared_banks()


def test_ordered_responses_agree_with_explicit_csf_columns(small):
    _, f, pot = small
    spin, energy, _ = nr._ionic(f, pot)
    n = 6
    spin = {k: s[:n] for k, s in spin.items()}
    e = {k: v[:n] for k, v in energy.items()}
    blocks = nr._responses(f, spin, e)
    oracle = {k: [] for k in spin}
    zero = {k: np.zeros((n, n)) for k in spin}
    for j in (0, 1):
        channels, coulomb = pair._build(f, spin, zero, j)
        for p, m in [(-1, 0)] if j == 0 else [(1, 0), (-2, 0), (1, 1), (-2, 1)]:
            col = channels.index((-1, p)) * n * n + m
            columns = list(nr._column(f, spin, p, m))
            if not j:
                amps = pair._radial_pairs(n, channels, coulomb[:, 0])
                expected = [amps[a] for a, b in channels]
            else:
                expected = coulomb[:, col].reshape(len(channels), n, n)
            target = e[-1][0] + e[p][m]
            for (a, b, c), v in zip(columns, expected, strict=True):
                assert_allclose(c, v, atol=1e-11, rtol=1e-11)
                gap = e[a][:, None] + e[b][None, :] - target
                rows = np.zeros_like(gap)
                for u, t in np.ndindex(gap.shape):
                    if a == -1 and u == 0 and t < 1 + j:
                        continue
                    rows[u, t] = -v[u, t] / gap[u, t]
                oracle[a].append(rows)
                oracle[b].append(rows.T)
    for k, v in blocks.items():
        assert_allclose(v, oracle[k], atol=1e-11, rtol=1e-11)


def test_metric_nesting_and_orthogonal_covariance(small):
    _, f, pot = small
    rng = np.random.default_rng(230)
    spun = f.spinors.copy()
    for k in dict.fromkeys(key[1] for key in f.keys):
        ids = [i for i, (_, a) in enumerate(f.keys) if a == k and i]
        rotation = np.linalg.qr(rng.standard_normal((len(ids), len(ids))))[0]
        spun[ids] = np.einsum("ij,jak->iak", rotation, spun[ids])
    smallspace, _, tail = nr._contract(f, pot, 7)
    expanded, _, tail2 = nr._contract(f, pot, 8)
    rotated, _, _ = nr._contract(replace(f, spinors=spun), pot, 7)
    assert_allclose(smallspace[-1][0], f.spinors[0], atol=1e-10, rtol=0)
    ws = f.cache.bsp_data
    for k, v in smallspace.items():
        assert tail2[k] < tail[k]
        _, metric = pair.rpa.build_dirac_matrices(
            ws["ns"], k, f.nuclear_charge, ws, pot
        )
        for w in (v, expanded[k], rotated[k]):
            projected = v.reshape(7, -1) @ metric @ w.reshape(len(w), -1).T
            assert_allclose(projected @ projected.T, np.eye(7), atol=1e-9, rtol=0)


def test_breit_both_parities_signed_entries_and_eigenstates(small):
    r, f, pot = small
    spin, _, _ = nr._contract(f, pot, 7)
    channels = [pair._channels(list(spin), j) for j in (0, 1)]
    sizes = (len(channels[0]) * 28, len(channels[1]) * 49)
    fast = nr._magnetic(f, spin, channels, sizes)
    for j, t in enumerate(fast):
        slow = pr._magnetic(f, spin, channels[j], j, len(t))
        assert_allclose(t, slow, atol=1e-12, rtol=1e-12)
    kw = dict(nuclear_mass_me=72900.0, lmax=2, radial=7)
    a = nr.solve(r, **kw)
    b = nr.solve(r, **kw, fused=False)
    for name, stage in a.stages.items():
        for k, v in stage.items():
            if k == "residual":
                assert max(v, b.stages[name][k]) < 1e-7
            else:
                assert_allclose(v, b.stages[name][k], atol=1e-9, rtol=0)


def test_reject_degenerate_boundary_or_invalid_parent(small):
    r, _, _ = small
    with pytest.raises(ArithmeticError, match="degenerate"):
        nr._basis([np.eye(9)], [], 6)
    for kw in (
        dict(radial=2),
        dict(lmax=0),
        dict(fused=0),
        dict(residual_p=1),
        dict(radial=6),
    ):
        with pytest.raises(ValueError):
            nr.solve(r, nuclear_mass_me=72900, **kw)
    for v in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            nr.solve(r, nuclear_mass_me=v)
    with pytest.raises(MemoryError):
        nr.solve(r, nuclear_mass_me=72900, max_bytes=1)
    with pytest.raises(ValueError, match="bare"):
        nr.solve(replace(r, calculation_spec=None), nuclear_mass_me=72900)


def test_residual_tail_changes_space_but_keeps_bare_hamiltonian(small):
    _, f, pot = small
    anchored, h, _ = nr._contract(f, pot, 7)
    ws = f.cache.bsp_data
    for k in (1, -2):
        old, _ = pair._contract(f, pot, k, 7, residual_p=True)
        ion, metric = pair.rpa.build_dirac_matrices(
            ws["ns"], k, f.nuclear_charge, ws, pot
        )
        x = anchored[k].reshape(7, -1)
        q = old[:4].reshape(4, -1) @ metric @ x.T
        assert_allclose(q @ q.T, np.eye(4), atol=1e-10, rtol=0)
        # The rotation diagonalizes a positive block spanning ~10^8 Ha.
        # Check its backward error in units of the full operator norm.
        ids = [i for i, (_, a) in enumerate(f.keys) if a == k]
        y = f.spinors[ids].reshape(len(ids), -1)
        scale = np.finfo(float).eps * np.linalg.norm(y @ ion @ y.T)
        assert_allclose(h[k], x @ ion @ x.T, atol=scale, rtol=0)


@pytest.fixture(scope="module")
def archive():
    return radial_score.replay()


def test_all_archived_physics_and_benchmark(archive):
    raw = archive["raw"]
    for panel in raw.values():
        for row in panel["cases"]:
            assert tuple(row["stages"]) == ("dc", "breit", "recoil", "qed")
            for t in row["stages"].values():
                assert t["residual"] < 1e-7
                assert 0 < min(t["primary_weight"]) <= max(t["primary_weight"]) <= 1
                assert min(t["strength"]) > 0
                assert t["fsum"] > sum(t["strength"])
                assert t["alpha"] > 0
    bench = raw["bench"]
    assert bench["max_error"] < 1e-9
    assert bench["guard"]


def test_helium_needs_the_diffuse_coulomb_tail(archive):
    def he(tag):
        cases = archive["raw"][tag]["cases"]
        return next(r["stages"]["qed"] for r in cases if r["mesh"][0] == 2)

    free, anchored = he("free_base"), he("base")
    assert abs(free["strength"][3] - HE_F[3].value) > HE_F[3].uncertainty
    for n, obs in HE_F.items():
        assert abs(anchored["strength"][2 * n - 3] - obs.value) < obs.uncertainty
    assert abs(anchored["fsum"] - 2) < abs(free["fsum"] - 2)
    assert abs(anchored["alpha"] - HE_ALPHA.value) > HE_ALPHA.uncertainty


def test_increment_and_cross_controls(archive):
    def stage(tag, index=0):
        return archive["raw"][tag]["cases"][index]["stages"]["qed"]

    for a, b in (
        (stage("radial", 1), stage("radial")),
        (stage("spline"), stage("spline", 1)),
        (stage("higher", 1), stage("higher", 2)),
        (stage("angular", 2), stage("cross")),
    ):
        for i in (1, 3):
            assert abs(a["omega"][i] - b["omega"][i]) * HARTREE_EV < 1e-3
            assert abs(a["strength"][i] - b["strength"][i]) < 1e-5


def test_old_and_independent_observations_stay_distinct(archive):
    panels = archive["results"]["panels"]
    dev = panels["development"]
    assert len(dev) == 20 and sum("error_f" in r for r in dev) == 18
    assert len(panels["ti_fe"]) == 9
    assert len(panels["additional"]) == 17
    assert len({(r["z"], r["line"]) for r in panels["additional"]}) == 7
    assert len(panels["kr"]) == 7
    assert {r["z"] for r in panels["additional"]}.isdisjoint(
        r["z"] for r in dev + panels["ti_fe"]
    )
    assert panels["jet"]["unc_eV"] == 5
    assert len(panels["beta"]) == 5
    old = next(r for r in dev if r["z"] == 18 and r["index"] == 3)
    plt = panels["beta"][0]
    assert old["energy_eV"]["anchored"] == plt["energy_eV"]["anchored"]
    assert abs(old["error_eV"]["anchored"]) > abs(old["error_eV"]["dc"])
    assert abs(plt["error_eV"]["anchored"]) < abs(plt["error_eV"]["dc"])
    assert old["unc_eV"] > 25 * plt["unc_eV"]
    w = next(r for r in dev if r["z"] == 18 and r["index"] == 1)
    assert abs(w["error_eV"]["anchored"]) < abs(w["error_eV"]["previous"])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ar w at matched rank still misses the 8 meV interval",
)
def test_absolute_ar_w(archive):
    panel = archive["results"]["panels"]["development"]
    w = next(r for r in panel if r["z"] == 18 and r["index"] == 1)
    assert abs(w["error_eV"]["anchored"]) <= w["unc_eV"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Both distinct-line MAE comparisons still favor Artemyev",
)
def test_external_line_mae(archive):
    d = archive["results"]["summary"]
    assert all(
        d[k]["anchored"]["equal_line_mae_eV"] < d[k]["artemyev"]["equal_line_mae_eV"]
        for k in ("ti_fe", "additional")
    )


def test_joint_large_space_upper_lower_and_increments(archive):
    import json

    from docs.gw_feedback import joint

    data = json.loads((joint.HERE / "joint.json").read_bytes())
    assert data["sources"] == joint.sources()
    cases = data["cases"]
    assert [tuple(r["mesh"][2:]) for r in cases] == list(joint.JOBS)
    base = archive["raw"]["base"]["cases"][0]
    for case in cases:
        assert case["mesh"][:2] == [18, 100]
        assert case["mass_me"] == base["mass_me"]
        for stage in case["stages"].values():
            assert stage["residual"] < 1e-7
            assert_allclose(
                np.array(stage["upper"]) - stage["ground"],
                stage["omega"],
                rtol=0,
                atol=1e-12,
            )
            assert np.all(np.diff(stage["omega"]) > 0)
            assert np.all(
                np.diff(np.asarray(stage["strength"]).reshape(2, 2), axis=1) > 0
            )
    final = cases[0]["stages"]["qed"]
    for case in cases[1:]:
        prev = case["stages"]["qed"]
        for key, tol in [("omega", 1e-3 / HARTREE_EV), ("strength", 1e-5)]:
            assert np.max(abs(np.subtract(final[key], prev[key])[1::2])) < tol
