"""Independent radial, derivative, state, ledger and comparison checks."""

from copy import deepcopy

import numpy as np
import pytest

from atomx.methods.dirac_fock import DFSolver
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from atomx.numerics.radial_integration import cumulative_radial_integral
from atomx.properties.transitions import kl_magnetic as mag
from docs.nist_response import field


def test_gauss_prefix_and_its_euclidean_adjoint():
    ws = prepare_bspline_data(make_knots(19, 5, 0.01, 20.0), 19, 5)
    rng = np.random.default_rng(122)
    w = ws["grw"]
    x, y = rng.normal(size=(2, 3, *w.shape))
    z = mag._prefix(x, w)
    np.testing.assert_allclose(
        z, [cumulative_radial_integral(a, ws) for a in x], rtol=1e-13, atol=1e-13
    )
    assert np.vdot(x, mag._prefix(y, w, True)) == pytest.approx(
        np.vdot(z, y), abs=1e-12, rel=1e-13
    )


@pytest.mark.parametrize("balanced", [False, True])
def test_native_static_triangles_and_all_component_derivatives(balanced):
    ws = prepare_bspline_data(
        make_knots(22, 7, 0.01, 12.0), 22, 7, kinetic_balance=balanced
    )
    kappas = (-1, 1, -2, 2, -3, -1)
    q = (1, 2, 4, 4, 6, 2)
    op = mag._Breit(ws, kappas, q)
    rng = np.random.default_rng(233)
    x = rng.normal(size=(len(q), 2, 22)) * 0.2

    def wave(arr):
        return [
            (*u, n, k, str(i))
            for i, (u, n, k) in enumerate(zip(arr, q, kappas, strict=True))
        ]

    def dbsr(arr):
        return mag.db.compute_dbsr_breit_energy(wave(arr), ws)

    e, g = op.evaluate(x)
    assert e == pytest.approx(dbsr(x), abs=1e-12, rel=1e-12)
    np.testing.assert_allclose(np.vdot(x, g), 4 * e, rtol=1e-13, atol=1e-13)
    # Probe P and Q independently, including both orientations of each pair.
    for i in range(len(q)):
        for j in (0, 1):
            dx = np.zeros_like(x)
            dx[i, j] = rng.normal(size=22)
            v = (dbsr(x + 1e-5 * dx) - dbsr(x - 1e-5 * dx)) / 2e-5
            assert np.vdot(g, dx) == pytest.approx(v, abs=2.0e-9, rel=1.0e-8)
    # A lone electron has no pair term, even off the radial manifold.
    e, g = mag._Breit(ws, [-1], [1]).evaluate(x[:1])
    assert e == 0 and not g.any()


def test_cayley_rotation_with_deexcitation_and_nonzero_cross_block():
    rng = np.random.default_rng(799)
    n = 3
    i, j = np.array([1, 2]), np.array([0, 0])
    x = rng.normal(size=14) * 0.07
    y = rng.normal(size=(7, 3))

    def dense(t):
        a = np.zeros((7, 7))
        a[i, j] = t[:2]
        a[n:, :n] = t[2:].reshape(4, 3)
        a = (a - a.T) / 2
        return np.linalg.solve(np.eye(7) - a, np.eye(7) + a)[:, :n]

    u, pull = mag._rotate(n, (i, j), x)
    np.testing.assert_allclose(u, dense(x), atol=1e-14)
    np.testing.assert_allclose(u.T @ u, np.eye(n), atol=1e-14)
    fd = [np.vdot(y, dense(x + d) - dense(x - d)) / 2e-6 for d in np.eye(len(x)) * 1e-6]
    np.testing.assert_allclose(pull(y), fd, rtol=5e-8, atol=1e-9)
    e = np.array([-9.0, -3.0, -1.0, -0.5, 0.1, 2.0, 6.0])
    block = mag._Block(list(range(n)), np.eye(7), np.eye(7), e, np.array([1, 2, 2]))
    assert np.all(block.chart(np.inf, True)[2][:2] < 0)
    assert len(block.chart(1, False)[2]) == 6
    e[3] = -1
    with pytest.raises(ValueError, match="gap"):
        block.chart(np.inf, False)


@pytest.mark.slow
def test_real_ca_vacancy_signed_saddle_and_independent_slater_energy(monkeypatch):
    solvers = []
    native = DFSolver.solve

    def keep_solver(self, *args, **kwargs):
        solvers.append(self)
        return native(self, *args, **kwargs)

    monkeypatch.setattr(DFSolver, "solve", keep_solver)
    result, _ = field.run.kl.vacancy(*field.run.ALL["Ca"], "K", 120)
    # Shabaev can invoke separate reference solves. Identify the intended
    # Coulomb problem by its native workspace and shell occupations.
    solver = next(
        s
        for s in solvers
        if s.bsp_data is result._bsp_data and s.subshells == result.subshells
    )
    with pytest.raises(ValueError, match="one-hole"):
        mag.MagneticResponse(result, "L3")
    model = mag.MagneticResponse(result, "K")
    chart = model.chart()
    for options in (dict(coupling=1.02), dict(limit=0), dict(mix="none")):
        with pytest.raises(ValueError):
            model.solve(**options)
    with pytest.raises(ValueError, match="parameters"):
        model.unpack(chart, np.full_like(chart[1], np.nan))
    angles, out = model.solve()
    assert out["gradient_Ha"] < 1e-7
    assert out["occupied_rotations"] == 3
    assert out["dc_change_Ha"] > 0 and out["response_Ha"] < 0
    assert out["response_Ha"] == pytest.approx(-0.000776 / field.HARTREE_EV, abs=2e-8)
    # Reconstruct stationarity in the native metric, independently of
    # the reverse Cayley map. Include equal-occupation gauge directions.
    orbitals, _ = model.unpack(chart, angles)
    grad = model.dc.evaluate(orbitals)[1] + model.breit.evaluate(orbitals)[1]
    for block in model.blocks:
        idx = block.indices
        n = len(idx)
        c = block.coefficients
        u = c.T @ block.metric @ orbitals[idx].reshape(n, -1).T
        g = c.T @ grad[idx].reshape(n, -1).T
        projected = u.T @ g
        assert np.linalg.norm(projected - projected.T) < 2e-7
        assert np.linalg.norm(g - u @ projected) < 2e-7
    # Verify a saddle directly in local coordinates, and recompute every
    # off-stationary energy with the original scalar Slater and DBSR paths.
    for index, sign in ((np.argmin(chart[1]), -1), (np.argmin(abs(chart[1])), 1)):
        shifted = []
        for step in (-1.0e-4, 1.0e-4):
            trial = angles.copy()
            trial[index] += step
            x, _ = model.unpack(chart, trial)
            orbitals = {}
            occ = []
            for s, u in zip(result.subshells, x, strict=True):
                orbitals.setdefault(s.kappa, []).append((*u, s.occupation))
                occ.append((*u, s.occupation, s.kappa, s.label))
            dc = solver._compute_total_energy(orbitals)[0]
            b = mag.db.compute_dbsr_breit_energy(occ, model.ws)
            np.testing.assert_allclose(
                model.evaluate(chart, trial)[:2], [dc, b], rtol=0, atol=1.0e-10
            )
            shifted.append((dc - model.reference[0]) + (b - model.reference[1]))
        assert sign * (np.mean(shifted) - out["response_Ha"]) > 0
    model.dc.cache.release_shared_banks()


@pytest.fixture(scope="module")
def data():
    return field.compare.read(field.HERE / "field.json")


def test_complete_replay_and_once_only_response(data):
    r = field.replay(data)
    assert r["numerical_pass"] and r["beats_all_three"]["unclipped"]
    assert r["paired_mae_difference_eV"]["unclipped"][1] < 0
    assert r["hypothesis"]["Ca"]
    assert len(data["states"]) == 18
    assert r["rss_bound_MiB"] < 8192
    for n in field.NAMES:
        baseline = r["energies_eV"]["unclipped"][n]
        states = {
            d["hole"]: d["trials"]["full"]
            for d in data["states"]
            if d["ns"] == 120 and d["name"] == n
        }
        for h in ("L2", "L3"):
            k = "K" + h
            increment = (
                states["K"]["response_Ha"] - states[h]["response_Ha"]
            ) * field.HARTREE_EV
            assert baseline[k] + increment == pytest.approx(
                r["energies_eV"]["responded"][n][k], abs=1e-10, rel=0
            )
    assert r["increments_eV"]["Ca"]["120"]["full"]["centroid"] == pytest.approx(
        0.00258055, abs=1e-7
    )
    assert r["increments_eV"]["Xe"]["120"]["full"]["centroid"] == pytest.approx(
        0.16069531, abs=1e-7
    )


@pytest.mark.parametrize(
    "change",
    [
        "gradient",
        "identity",
        "duplicate",
        "derivative",
        "endpoint",
        "mask",
        "source",
        "occupations",
        "cost",
    ],
)
def test_rejects_mismatched_and_nonstationary_results(data, change):
    d = deepcopy(data)
    s = d["states"][0]
    if change == "gradient":
        s["trials"]["half"]["gradient_Ha"] = 1.0e-3
    elif change == "identity":
        s["trials"]["full"]["minimum_retained"] = 0.5
    elif change == "duplicate":
        s["trials"]["full"]["response_Ha"] += s["reference"]["terms_Ha"]["Breit"]
    elif change == "derivative":
        s["derivative"]["values_Ha"][0][0] += 0.01
    elif change == "endpoint":
        s["endpoint"]["dbsr_Ha"] += 1e-5
    elif change == "mask":
        d["states"].append(s)
    elif change == "cost":
        d["workers"] = 0
    elif change == "source":
        d["sources"].clear()
    else:
        s["reference"]["occupation"]["1s1/2"] = 3
    with pytest.raises((ValueError, ArithmeticError)):
        field.summarize(d)


@pytest.mark.xfail(
    strict=True,
    reason="The static field alone does not halve both high-Z centroid errors",
)
def test_large_z_hypothesis(data):
    h = data["report"]["hypothesis"]
    assert h["Xe"] and h["Ba"]


@pytest.mark.xfail(
    strict=True, reason="Absolute KL accuracy still falls short of NIST Theory"
)
def test_theory_target(data):
    assert data["report"]["beats_all_three"]["NIST"]
