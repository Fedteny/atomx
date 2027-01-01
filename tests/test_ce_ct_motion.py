import numpy as np
import pytest
from test_ce_orbital import _args, _fci
from test_ce_orbital import h8 as h8

from docs.branch_physics import ce_ct_motion as motion
from docs.branch_physics import ce_mobile, ce_orbital


@pytest.mark.parametrize("pairs", [2, 3])
@pytest.mark.parametrize("bath", [False, True])
def test_free_fci(h8, pairs, bath):
    mf, o, v, d, b = _args(h8, bath)
    fixed = ce_orbital._Chart(mf, o, v, d, b, pairs)
    mobile = ce_mobile._Mobile(fixed, fixed.initial)
    model = motion._Free(fixed, mobile, mobile.start)
    model.initial = model.start
    oracle = _fci(mf, model, b)
    x = model.start + np.random.default_rng(399).normal(0, 0.04, len(model.start))
    ref, exact_overlap, exact_mu = oracle(x)
    e, g = model.value(x)
    overlap, mu = model.observe(x)
    assert e == pytest.approx(ref, abs=1e-11, rel=0)
    assert overlap == pytest.approx(exact_overlap, abs=1e-11, rel=0)
    np.testing.assert_allclose(mu, exact_mu, atol=1e-11, rtol=0)
    h = 2e-6
    numerical = [
        (oracle(x + dz)[0] - oracle(x - dz)[0]) / (2 * h) for dz in np.eye(len(x)) * h
    ]
    np.testing.assert_allclose(g, numerical, atol=1e-8, rtol=0)


def test_singles_and_recentring(h8):
    mf, o, v, d, b = _args(h8, True)
    fixed = ce_orbital._Chart(mf, o, v, d, b, 3)
    mobile = ce_mobile._Mobile(fixed, fixed.initial)
    chart = motion._Free(fixed, mobile, mobile.start)
    chart.initial = chart.start
    oracle = _fci(mf, chart, b)
    x = chart.start + np.random.default_rng(1945).normal(0, 0.025, len(chart.start))
    y = motion._Free(fixed, chart, x)
    ref, w, mu = oracle(x)
    assert y.value(y.start)[0] == pytest.approx(ref, abs=1e-11, rel=0)
    assert y.observe(y.start)[0] == pytest.approx(w, abs=1e-11, rel=0)
    td = y.singles(y.start, v)
    assert 0 < np.vdot(td, td) < 1
    dipole = np.sqrt(2) * np.einsum("aij,ij->a", fixed.o.T @ fixed.position @ v, td)
    np.testing.assert_allclose(dipole, mu, atol=1e-11, rtol=0)
    initial = chart.singles(chart.initial, v)
    assert np.vdot(initial, td) == pytest.approx(w, abs=1e-11, rel=0)
    chart.value(x)
    obs = chart.diagnostics(x, v, (np.eye(4), np.eye(4), None), np.eye(16))
    assert obs["singles_weight"] == pytest.approx(obs["ct_singles_weight"])
    assert obs["oxygen_p_to_4f"] == pytest.approx(1)


def test_complete_ct_multiplet_invariance():
    rng = np.random.default_rng(991)
    a = rng.normal(size=(14, 5))
    lines = [
        dict(first_root=1, multiplicity=2, oxygen_p_to_4f=0.9),
        dict(first_root=3, multiplicity=1, oxygen_p_to_4f=0.1),
        dict(first_root=4, multiplicity=2, oxygen_p_to_4f=0.5),
    ]
    q = motion._span(a, lines)
    assert q.shape == (14, 4)
    selected = a[:, [0, 1, 3, 4]]
    oracle = selected @ np.linalg.solve(selected.T @ selected, selected.T)
    np.testing.assert_allclose(q @ q.T, oracle, atol=1e-12, rtol=0)
    a[:, :2] = a[:, :2] @ np.linalg.qr(rng.normal(size=(2, 2)))[0]
    q = motion._span(a, lines)
    np.testing.assert_allclose(q @ q.T, oracle, atol=1e-12, rtol=0)
    a[:, 0] = a[:, 1]
    with pytest.raises(ArithmeticError, match="singular"):
        motion._span(a, lines)
    with pytest.raises(ArithmeticError, match="no CT"):
        motion._span(a, [lines[1]])


def test_branch_tracking_distinguishes_projection_from_overlap():
    info = dict(oxygen_p_to_4f=0.8, oscillator_strength=1e-4, fidelity=0.9)
    assert motion._status([info], True).startswith("tracked")
    assert motion._status([info, dict(info, fidelity=0.5), info], True).startswith(
        "distinct"
    )
    assert motion._status([dict(info, oxygen_p_to_4f=0.49)], True).startswith("lost")
    assert motion._status([dict(info, oscillator_strength=0)], True).startswith("lost")
    assert motion._status([info], False) == "unresolved"


def test_full_release_recovers_stationary_phase_and_rank(h8):
    mf, o, v, d, b = _args(h8, True)

    def solve(sign):
        fixed = ce_orbital._Chart(mf, o, v, sign * d, b, 3)
        x, _ = ce_mobile._locked(fixed)
        mobile = ce_mobile._Mobile(fixed, x)
        root = ce_mobile._stationary(mobile)
        return motion.release(
            fixed, mobile, root, v, (np.eye(4), np.eye(4), None), np.eye(16)
        )

    a, beta = solve(1), solve(-1)
    for r in [a, beta]:
        last = r["last"]
        assert r["status"] == "tracked bright CT stationary point"
        assert last["energy_eV"] < r["first"]["energy_eV"]
        assert r["minimum_fidelity"] > 0.5 and r["first_lost_step"] is None
        assert max(last["orbital_Ha"], last["particle_Ha"]) < 1e-8
        assert last["coefficient_Ha"] < 1e-9
        assert max(r["metric"], r["ground_exclusion"]) < 1e-9
        assert len(r["singular_values"]) == 3
        assert np.linalg.norm(r["singular_values"]) == pytest.approx(
            1, abs=1e-12, rel=0
        )
    assert a["last"]["energy_eV"] == pytest.approx(
        beta["last"]["energy_eV"], abs=1e-10, rel=0
    )
    np.testing.assert_allclose(
        a["last"]["transition_dipole_au"],
        -np.array(beta["last"]["transition_dipole_au"]),
        rtol=0,
        atol=1e-8,
    )


@pytest.fixture(scope="module")
def stored():
    import json
    from pathlib import Path

    return json.loads(Path(motion.__file__).with_suffix(".json").read_bytes())


def test_identity_and_experimental_observable(stored, tmp_path):
    from pathlib import Path

    from atomx.constants import HARTREE_CM1, HARTREE_EV
    from scripts.experimental_sources import ce_efg, ce_mg

    data = stored
    db = tmp_path / "facts.sqlite"
    ce_efg.build(db)
    observed = ce_mg.read(db)["ct"]
    assert observed["metadata"]["channel"] == "absorption onset"
    assert data["observation"] == observed
    assert data["onset_eV"] == pytest.approx(
        1e7 / observed["nm"] * HARTREE_EV / HARTREE_CM1, rel=0, abs=1e-13
    )
    source = data["source"]
    for f in (
        motion.__file__,
        ce_mobile.__file__,
        Path(ce_mobile.__file__).with_suffix(".json"),
    ):
        p = Path(f).resolve()
        assert source["sha256"][
            str(p.relative_to(p.parents[2]))
        ] == motion.ce_structure.sha(p)
    assert data["load_ok"] == (max(data["load"]) < 16)
    assert source["pairs"] == 3 and source["oxygen_basis"] == "def2-svp"
    assert data["wall_s"] > 0 and data["cpu_with_children_s"] > 0


def test_reference_and_released_coordinates(stored):
    import json
    from pathlib import Path

    rows = stored["results"]
    earlier = json.loads(Path(ce_mobile.__file__).with_suffix(".json").read_bytes())[
        "results"
    ]
    assert [r["constrained"] for r in rows] == [False, True]
    for row, ref in zip(rows, earlier, strict=True):
        assert row["n_roots"] == 96
        assert row["response_residual_Ha"] < 1e-8
        assert row["response_metric_error"] < 1e-10
        assert row["ct_span_size"] == (40 if row["constrained"] else 56)
        assert row["environment"]["stationary"]["electrons"] == 106
        assert row["response_s"] < row["through_anchor_s"] < row["wall_s"]
        assert row["bright"]["first_root"] == ref["bright"]["first_root"]
        np.testing.assert_allclose(
            row["bright"]["f_tensor"], ref["bright"]["f_tensor"], atol=1e-9, rtol=0
        )
        assert row["bright"]["energy_eV"] == pytest.approx(
            ref["bright"]["energy_eV"], abs=1e-8, rel=0
        )
        out = row["release"]
        before = out["first"]
        assert before["energy_eV"] == pytest.approx(
            ref["result"]["energy_eV"], abs=1e-8, rel=0
        )
        assert before["oscillator_strength"] == pytest.approx(
            ref["result"]["oscillator_strength"], abs=1e-10, rel=0
        )
        assert before["fidelity"] == pytest.approx(
            ref["result"]["initial_final_overlap"] ** 2, abs=1e-8, rel=0
        )
        assert before["fidelity"] > 0.5
        assert (
            min(before[k] for k in ("orbital_Ha", "particle_Ha", "coefficient_Ha"))
            > 1e-8
        )
        for state in (before, out["last"]):
            assert (
                0 <= state["ct_singles_weight"] <= state["singles_weight"] <= 1 + 1e-10
            )
            assert state["fidelity"] <= state["singles_weight"] + 1e-10
            mu = np.array(state["transition_dipole_au"])
            assert state["oscillator_strength"] == pytest.approx(
                (2 / 3) * (state["energy_eV"] / motion.HARTREE_EV) * (mu @ mu),
                abs=1e-14,
                rel=0,
            )


def test_unscaled_rotation_and_coefficient_residuals(h8):
    """Rebuild determinants directly on native orthogonal tangent directions."""
    from scipy.linalg import expm

    mf, o, v, d, b = _args(h8, True)
    fixed = ce_orbital._Chart(mf, o, v, d, b, 3)
    mobile = ce_mobile._Mobile(fixed, fixed.initial)
    chart = motion._Free(fixed, mobile, mobile.start)
    x = chart.start + np.random.default_rng(6273).normal(0, 0.07, len(chart.start))
    chart.value(x)
    closed, c, a, m = chart.unpack(x)
    p, r = chart.p, chart.core.r
    h0 = chart.o
    w = r - h0 @ a.T
    complement = w @ np.linalg.inv(np.linalg.cholesky(w.T @ fixed.s @ w)).T
    assert np.linalg.norm(complement.T @ fixed.s @ closed) < 1e-12
    n, k = c.shape
    nr = len(r.T)

    class Physical:
        o = h0
        initial = np.zeros(nr * (n + k) + n * k)

        def unpack(self, t):
            do, dp, dc = np.split(t, [nr * n, nr * (n + k)])
            g = np.zeros((k + nr, k + nr))
            g[k:, :k] = dp.reshape(nr, k)
            g[:k, k:] = -g[k:, :k].T
            rotated = np.column_stack((p, r)) @ expm(g)
            self.p, rnew = rotated[:, :k], rotated[:, k:]
            h = (h0 + rnew @ a) @ m + complement @ do.reshape(nr, n)
            h = h @ np.linalg.inv(np.linalg.cholesky(h.T @ fixed.s @ h)).T
            y = c + dc.reshape(n, k)
            return h, y / np.linalg.norm(y), None, None

    frame = Physical()
    oracle = _fci(mf, frame, b)
    step = 2e-6
    diffs = [
        (oracle(t)[0] - oracle(-t)[0]) / (2 * step)
        for t in step * np.eye(len(frame.initial))
    ]
    go, gp, gc = np.split(diffs, [nr * n, nr * (n + k)])
    np.testing.assert_allclose(
        (np.linalg.norm(go), np.linalg.norm(gp), np.linalg.norm(gc) / 2),
        (chart.orbital, chart.particle, chart.coefficient),
        rtol=0,
        atol=1e-8,
    )
