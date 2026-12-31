"""Numerical and physical regression gates for the two-field KL audit."""

import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atomx.corrections import qed
from atomx.corrections.qedmod import get_backend
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from atomx.properties.transitions import kl_mixed as mix
from docs.nist_mixed import mixed as study


@pytest.mark.parametrize("balanced", [True, False])
def test_radiative_action_preserves_signed_off_diagonal_pq(balanced):
    z = 50
    n = 34
    ws = prepare_bspline_data(
        make_knots(n, 7, 1e-6, 10.0), n, 7, kinetic_balance=balanced
    )
    m = mix.self_energy_matrix(ws, z, -1)
    assert np.linalg.norm(m[:n, n:]) > 0
    ran = np.random.default_rng(302)
    u = ran.normal(size=(3, 2 * n))
    u[0, n:] = 0
    u[1, :n] = 0
    waves = [(v[:n], v[n:], -1) for v in u]
    s = get_backend("shabaev").radial_matrix(waves, ws, z)
    np.testing.assert_allclose(u @ m @ u.T, s, rtol=2e-10, atol=2e-10)

    def kernel(r):
        return qed.uehling_potential(r, z)

    vp = mix._vp_matrix(ws, kernel)
    assert not vp[:n, n:].any()
    np.testing.assert_allclose(
        u @ vp @ u.T,
        qed.short_range_radial_matrix(waves, ws, kernel),
        rtol=2e-11,
        atol=2e-10,
    )
    with pytest.raises(ValueError, match="projectors"):
        mix.self_energy_matrix(ws, z, 3)


def exact_points():
    # An indefinite coupled quadratic has a unique stationary saddle.
    h = np.array([[2.0, -1.0], [-1.0, -4.0]])
    magnetic = np.array([1.0, 3.0])
    se = np.array([2.0, -3.0])
    vp = np.array([-0.2, 0.5])
    wk = np.array([0.03, 0.01])
    points = {}
    for b, t, a in study.POINTS:
        op = se if a == "S" else se + vp + wk
        v = b * magnetic + t * op
        x = -np.linalg.solve(h, v)
        points[b, t, a] = dict(
            reduced_Ha=0.5 * x @ h @ x + x @ v,
            breit_Ha=x @ magnetic,
            insertion_Ha=x @ op,
            direct_Ha=dict(se=x @ se, vp=x @ vp, wk=x @ wk),
        )
    return points, [-magnetic @ np.linalg.solve(h, v) for v in (se, se + vp + wk)]


def test_exact_saddle_cross_derivatives_counted_once():
    pts, (se, q) = exact_points()
    values, gaps = study.differentiate(pts)
    assert values["SE_leading"] == pytest.approx(se)
    for k in ("Q_finite", "Q_leading", "radiative"):
        assert values[k] == pytest.approx(q)
    assert max(gaps.values()) < 1e-12
    pts[study.STEP, -study.STEP, "S"]["reduced_Ha"] += 1.0e-3
    with pytest.raises(ArithmeticError, match="mixed"):
        study.differentiate(pts)
    with pytest.raises(ValueError):
        list(mix.field_points(0))


@pytest.fixture(scope="module")
def data():
    return study.compare.read(study.HERE / "mixed.json")


@pytest.mark.slow
def test_live_xe_reference_phase_and_real_operator(data):
    # Re-enter the exact same reference and distinguish physical orbitals
    # from sign bits on zero-padded spline coefficients.
    row = next(
        r for r in data["states"] if (r["name"], r["hole"], r["ns"]) == ("Xe", "K", 120)
    )
    result, _ = study.run.kl.vacancy(*study.run.ALL["Xe"], "K", 120)
    m = mix.MixedResponse(result, "K")
    x, d = m.stationary(0, 0)
    raw = result.orbitals_by_subshell()
    for a, s in zip(x, result.subshells, strict=True):
        np.testing.assert_array_equal(a, raw[s.n, s.kappa][:2])
    if study.run.breit.spinor_hash(raw) == row["reference"]["spinor_sha256"]:
        # Check the canonical zero bits against the measured identity product.
        canonical = {k: (p + 0.0, q + 0.0, count) for k, (p, q, count) in raw.items()}
        assert (
            study.run.breit.spinor_hash(canonical) == row["points"][0]["spinor_sha256"]
        )
    assert d["angle_norm"] == 0
    assert d["dimension"] == row["points"][0]["dimension"]
    v = np.random.default_rng(845).normal(size=x.shape)
    v /= np.linalg.norm(v)
    x = x + 1.0e-3 * v
    for op in ("S", "Q"):

        def expectation(p, operator=op):
            t = m.trace(p)
            return t["se"] if operator == "S" else sum(t.values())

        e, g = m.action(x, op)
        assert e == pytest.approx(expectation(x), abs=1.0e-9, rel=0)
        difference = (
            expectation(x + 1.0e-4 * v) - expectation(x - 1.0e-4 * v)
        ) / 2.0e-4
        assert np.vdot(g, v) == pytest.approx(difference, abs=2.0e-8, rel=1e-8)
    # A complete physical endpoint and a signed mixed corner are solved
    # afresh, independently of the saved finite-difference reductions.
    for b, t, op in [(1.0, 0.0, "Q"), (study.STEP, -study.STEP, "S")]:
        _, current = m.stationary(b, t, op)
        saved = next(
            p for p in row["points"] if (p["b"], p["t"], p["operator"]) == (b, t, op)
        )
        assert current["gradient_Ha"] < 1e-7
        for k in ("dc_Ha", "breit_Ha", "insertion_Ha", "reduced_Ha"):
            assert current[k] == pytest.approx(saved[k], abs=1e-8, rel=0)
    for bad in ((-1.1, 0, "S"), (0, np.nan, "Q"), (1, 1, "local")):
        with pytest.raises(ValueError):
            m.stationary(*bad)
    m.magnetic.dc.cache.release_shared_banks()


def test_live_ionic_spectral_derivative(data):
    row = study.ion(50, 120)
    for k, v in row.items():
        np.testing.assert_allclose(
            v["analytic_F"],
            data["ions"]["cases"]["50"]["120"][k]["analytic_F"],
            atol=1.0e-6,
            rtol=0,
        )


def test_measurement_source_is_identical_up_to_import_order(data):
    raw = Path(study.__file__).read_bytes().split(b"\n# Controls", 1)[0].rstrip()
    assert hashlib.sha256(raw).hexdigest() == data["report"]["current_worker_sha256"]
    if data["report"]["import_sort_after_run"]:
        raw = raw.replace(
            b"ALPHA, BOHR_RADIUS_FM, C_SQ, HARTREE_EV",
            b"HARTREE_EV, ALPHA, BOHR_RADIUS_FM, C_SQ",
        )
    assert hashlib.sha256(raw).hexdigest() == data["worker_sha256"]


def test_replay_complete_kl_branches(data):
    r = study.replay(data)
    assert r["numerical_pass"]
    assert len(data["states"]) == 18
    assert all(len(v["points"]) == 26 for v in data["states"])
    assert r["rss_bound_MiB"] < 8192
    assert set(r["panels"]["transfer"]["errors_eV"]["mixed"]) == {"Cd"}
    for n in study.NAMES:
        inc = r["increments_eV"][n]["120"]
        for k in ("KL2", "KL3"):
            q = sum(inc[term][k] for term in ("se", "vp", "wk"))
            assert q == pytest.approx(inc["Q_finite"][k], abs=1e-6, rel=0)
            mixed = r["energies_eV"]["mixed"][n][k]
            original = r["energies_eV"]["original"][n][k]
            assert mixed - original == pytest.approx(
                inc["static"][k] + q, abs=1e-10, rel=0
            )


@pytest.mark.parametrize(
    "error",
    [
        "nucleus",
        "sign",
        "missing",
        "wrong_derivative",
        "saddle",
        "source",
        "duplicate",
        "operator",
        "mix",
    ],
)
def test_rejects_mismatched_fields(data, error):
    d = deepcopy(data)
    r = d["states"][0]
    if error == "nucleus":
        r["reference"]["nucleus"]["requested_mass_number"] += 1
    elif error == "sign":
        r["points"][5]["t"] *= -1
    elif error == "missing":
        r["points"].pop()
    elif error == "wrong_derivative":
        r["points"][3]["breit_Ha"] += 1e-4
    elif error == "saddle":
        r["points"][1]["gradient_Ha"] = 1e-3
    elif error == "source":
        d["worker_sha256"] = "0" * 64
    elif error == "duplicate":
        r["points"][1]["reduced_Ha"] += r["points"][1]["breit_Ha"]
    elif error == "operator":
        r["points"][1]["direct_Ha"]["se"] += 1e-3
    else:
        r["points"][0]["operator"] = "S"
    with pytest.raises((ValueError, ArithmeticError)):
        study.summarize(d)


def test_rejects_mismatched_ionic_measurement(data):
    bad = deepcopy(data)
    bad["ions"]["cases"]["40"]["120"]["2s"]["fields"][0]["pair_Ha"][0] += 0.05
    with pytest.raises(ArithmeticError):
        study.replay(bad)


@pytest.mark.xfail(
    strict=True,
    reason="Model radiative response still misses the ab initio two-electron screened SE targets",
)
def test_true_screening(data):
    assert all(v["within"] for v in data["ions"]["score"].values())


@pytest.mark.xfail(
    strict=True, reason="Full-panel line MAE remains over half the initial MAE"
)
def test_half_line_error(data):
    assert data["report"]["panels"]["all"]["halved"]


@pytest.mark.xfail(
    strict=True, reason="Absolute K alpha positions remain worse than NIST Theory"
)
def test_exceed_theory(data):
    assert data["report"]["panels"]["all"]["beats_all_three"]["NIST"]
