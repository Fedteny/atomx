"""Signed fields, nearest stationary root and physical-identity timing gates."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from atomx.methods.dirac_fock import DFSolver
from atomx.methods.vacancy_df import VacancyDF
from atomx.numerics.bspline import shell_exchange as sx
from docs.nist_mixed import fast, timing
from docs.nist_p0 import compare


def configuration(h):
    z, m, c = fast.xes.PANEL["Kr"]
    target = [
        replace(
            s, occupation=s.occupation - int((s.n, s.kappa) == fast.speed.ke._HOLES[h])
        )
        for s in fast.speed.ke._parent(z, c)
    ]
    return z, target, m


@pytest.fixture(scope="module", params=["K", "L2", "L3"])
def trial(request):
    n = 32
    v = VacancyDF(*configuration(request.param), ns=n, ks=7, corrections=False)
    v._energy_h0_matrices = {
        k: fast.build_dirac_matrices(n, k, v.Z, v.bsp_data, v._nuclear_potential)
        for k in v.groups
    }
    rng = np.random.default_rng(6407)
    groups = {k: [v.subshells[i] for i in ids] for k, ids in v.groups.items()}

    def vec():
        return np.pad(rng.normal(size=n - 3), (1, 2))

    raw = {
        k: [(vec(), 0.01 * vec(), s.occupation) for s in group]
        for k, group in groups.items()
    }
    v._orthonormalize_orbitals(
        raw, {k: hs[1] for k, hs in v._energy_h0_matrices.items()}
    )
    v._precompute_angular_coefficients(
        [(s, s.kappa, v.groups[s.kappa].index(i)) for i, s in enumerate(v.subshells)]
    )
    return v, groups, raw


def block(shells):
    return np.column_stack([np.concatenate(v[:2]) for v in shells])


def test_closed_projection_all_columns_against_separate_dbsr(trial):
    v, groups, raw = trial
    field = v._snapshot(raw, v.charges)
    for k, group in v.groups.items():
        first = int(k == v.hole_kappa)
        indices = group[first:]
        c = block(raw[k][first:])
        separate = []
        for i, x in zip(indices, c.T, strict=True):
            pp, qq, _, qp = v._build_hf_matrix_dbsr(i, raw, skip_pq_exchange=True)
            f = v._energy_h0_matrices[k][0] + np.block([[pp, qp.T], [qp, qq]])
            separate.append(c.T @ (f @ x))
        np.testing.assert_allclose(
            field(k, indices), np.array(separate).T, atol=1e-10, rtol=0
        )
    reference, current = deepcopy(raw), deepcopy(raw)
    a, b = {}, {}
    DFSolver._canonicalize_closed_subshells(v, reference, a, groups)
    v._canonicalize_closed_subshells(current, b, groups)
    assert a == pytest.approx(b, abs=1e-10)
    for k in groups:
        gram = block(current[k]).T @ v._energy_h0_matrices[k][1] @ block(reference[k])
        np.testing.assert_allclose(abs(gram), np.eye(len(gram)), atol=1e-10, rtol=0)


def test_rotation_is_exact_for_signed_pairs(trial):
    v, _, raw = trial
    k = v.hole_kappa
    full = v._snapshot(raw, v.capacity)(k, v.groups[k])
    original = v._compute_total_energy(raw)[0]
    for i in range(1, len(raw[k])):
        for theta in [-0.312, 0.074]:
            c, s = np.cos(theta), np.sin(theta)
            moved = deepcopy(raw)
            p, q, a = raw[k][0]
            r, t, b = raw[k][i]
            moved[k][0] = (c * p - s * r, c * q - s * t, a)
            moved[k][i] = (c * r + s * p, c * t + s * q, b)
            x = np.zeros(len(full))
            x[0], x[i] = c, -s
            assert v._compute_total_energy(moved)[0] - original == pytest.approx(
                full[0, 0] - x @ full @ x, abs=1e-9
            )
    reference, current = deepcopy(raw), deepcopy(raw)
    assert v._optimize_same_kappa_rotations(current, core_hole_stationary=False) == 0.0
    angle = DFSolver._optimize_same_kappa_rotations(v, reference)
    assert v._optimize_same_kappa_rotations(current) == pytest.approx(angle, abs=1e-10)
    np.testing.assert_allclose(
        block(current[k]), block(reference[k]), atol=1e-9, rtol=0
    )


def test_signed_sources_and_snapshot_identity(trial):
    v, _, raw = trial
    p, q = (np.stack([s[j] for s in v._flatten_orbitals(raw)]) for j in (0, 1))

    def field(w):
        return np.array(sx.direct_field(p, q, w, v._convol_cache))

    np.testing.assert_allclose(
        field(v.charges) - field(v.capacity),
        field(v.charges - v.capacity),
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ValueError):
        field(v.charges[:-1])
    with pytest.raises(ValueError):
        field(v.charges.astype(np.float32))
    bad = deepcopy(raw)
    k = v.hole_kappa
    a, b, c = bad[k][0]
    bad[k][0] = (a, b, c + 1)
    with pytest.raises(ValueError):
        v._snapshot(bad, v.charges)
    with pytest.raises(ValueError):
        v._snapshot(raw, v.capacity)(k, [-1])


def test_vacancy_scope():
    z, target, m = configuration("L2")
    with pytest.raises(ValueError):
        VacancyDF(z, list(reversed(target)), m)
    with pytest.raises(ValueError):
        VacancyDF(
            z,
            [
                replace(s, occupation=2 * abs(s.kappa) - int(s.label == "3p1/2"))
                for s in target
            ],
            m,
        )
    with pytest.raises(ValueError):
        VacancyDF(z, target[:-1], m)


@pytest.fixture(scope="module")
def data():
    return compare.read(fast.HERE / "fast.json")


def test_full_panel_and_load_exclusion(data):
    r = timing.replay(data)
    a, b, c, d, e, f = [run["external"]["wall_s"] for run in data["runs"]]
    assert r["costs"]["shared"]["external"]["paired"] == pytest.approx(
        (a + f) / (b + e)
    )
    assert r["costs"]["projected"]["external"]["paired"] == pytest.approx(
        (a + f) / (c + d)
    )
    busy = deepcopy(data)
    busy["runs"][1]["load1"][1] = 8.0
    result = timing.summarize(busy)
    assert not result["load_pass"]
    assert all(row["controlled_ratio"] is None for row in result["costs"].values())


@pytest.mark.parametrize(
    "bad",
    [
        "distance",
        "grid",
        "cost",
        "order",
        "neutral",
        "warm",
        "match",
        "photon",
        "residual",
    ],
)
def test_wrong_timing_or_state_fails(data, bad):
    d = deepcopy(data)
    row = d["runs"][2]
    kr = row["states"]["Kr"]
    if bad == "distance":
        d["match"]["states"]["Kr"]["K"]["shared"]["distances"]["1s1/2"] = 1e-5
    if bad == "grid":
        kr["neutral"]["counts"].pop("-1")
    if bad == "cost":
        row["external"]["wall_s"] = 0.1
    if bad == "order":
        d["runs"].reverse()
    if bad == "neutral":
        kr["neutral"]["wall_s"] = -1.0
    if bad == "warm":
        kr["L2"]["warmup"] = None
    if bad == "match":
        kr["L3"]["state"]["spinor_sha256"] = "0" * 64
    if bad == "photon":
        row["report"]["predictions_eV"]["Kr"]["splitting"] += 1e-4
    if bad == "residual":
        kr["K"]["state"]["residual"] = 1e-7
    with pytest.raises((ArithmeticError, ValueError)):
        timing.replay(d)


def test_contiguous_retest_preserves_every_solution(data):
    replica = compare.read(fast.HERE / "retest.json")
    timing.replay(replica)
    assert data["match"] == replica["match"]
    for a, b in zip(data["runs"], replica["runs"], strict=True):
        assert a["report"] == b["report"]
        assert a["affinity"] == b["affinity"]
        for n, r in a["states"].items():
            for h in fast.breit.HOLES:
                assert r[h]["state"] == b["states"][n][h]["state"]


@pytest.mark.xfail(
    strict=True, reason="Full six-atom cold-process panel remains below 10x"
)
def test_tenfold_wall():
    r = timing.replay(compare.read(fast.HERE / "retest.json"))
    assert r["costs"]["projected"]["tenfold"]
