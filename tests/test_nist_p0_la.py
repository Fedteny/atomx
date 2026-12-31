"""Spin-adapted La IV active-space and external-single checks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import _ops_sign
from atomx.numerics.slater_values import slater_values
from docs.nist_p0 import la


@pytest.fixture(scope="module")
def data():
    return json.loads(Path(la.__file__).with_suffix(".json").read_bytes())


def test_active_space_and_union_count():
    masks, _, ranks, j2, blocks = la.active_layout()
    assert len(masks) == len(set(masks)) == 12373
    assert np.bincount(ranks).tolist() == [1, 18, 644, 8730, 1517, 1168, 295]
    assert len(blocks) == 14
    assert sum(len(q) for _, q in blocks.values()) + 18 == len(masks)
    # The extra valence ranks and the compact CAS are disjoint.
    compact = sum((2 * j + 1) * sum(q >= 0) for j, (_, q) in blocks.items())
    assert compact + 84 == 38760
    for j, (c, q) in blocks.items():
        assert not np.any(abs(q) == 1)
        np.testing.assert_allclose((j2 @ c - j * (j + 1) * c).data, 0.0, atol=1e-10)
        selected = [la.included(name, q) for name in la.MODELS]
        for small, large in zip(selected[:-1], selected[1:], strict=True):
            assert np.all(~small | large)
    with pytest.raises(ValueError, match="space"):
        la.included("unknown", np.arange(3))


def test_external_single_to_double_against_determinant_graph():
    # Includes a 4p hole, a higher radial f, and an active 4f→5p decay.
    masks, spinors, _, _, _ = la.active_layout()
    p, h = (100, 3), (5, -2)
    ext_p, ext_h = (101, 3), (4, -2)
    spins = spinors + [
        (*k, m)
        for k in (ext_h, ext_p)
        for m in range(1 - 2 * abs(k[1]), 2 * abs(k[1]), 2)
    ]
    n = len(spins)
    index = list(dict.fromkeys(s[:2] for s in spins))
    ref = la.REFERENCE | sum(1 << i for i, s in enumerate(spins) if s[:2] == ext_h)
    occupied = [i for i in range(n) if ref >> i & 1]
    # Nontrivial real, pair-symmetric, antisymmetric tensor, independent
    # of parity selection rules. Form h = −sum_occ g for the reference F=0.
    rng = np.random.default_rng(5637)
    x = rng.normal(size=(n, n, 2))
    x -= x.swapaxes(0, 1)
    g = np.einsum("abi,cdi->abcd", x, x)
    one = -sum(g[:, i, :, i] for i in occupied)

    def vector(a, b, c, d):
        i, j, l = map(spins.index, (a, b, d))
        return np.array(
            [
                g[i, j, spins.index((*key, c[1])), l] if key[1] == c[0] else 0
                for key in index
            ]
        )

    pairs = [(p, h), (ext_p, h), (p, ext_h), (ext_p, ext_h)]
    d, double_single, _ = la.mixed_block(
        2, pairs, {k: i for i, k in enumerate(index)}, vector
    )
    doubles = [masks[i] | (ref ^ la.REFERENCE) for i in d]
    singles = []
    amplitudes = []
    for col, (part, hole) in enumerate(pairs):
        for m, w in la.rpa._ph_tensor(part[1], hole[1], 4):
            a = spins.index((*part, m))
            k = spins.index((*hole, m))
            singles.append(ref ^ (1 << k) ^ (1 << a))
            amplitudes.append(
                w * _ops_sign(ref, [(a, True), (k, False)]) * np.eye(4)[col]
            )
    ptr = np.minimum(np.arange(len(doubles) + len(singles) + 1), len(doubles)) * len(
        singles
    )
    cols = np.tile(len(doubles) + np.arange(len(singles)), len(doubles))
    values = slater_values(
        np.asarray(doubles + singles, dtype=np.uint64), one, g, ptr, cols
    )
    direct = values.reshape(len(doubles), -1) @ amplitudes
    assert np.all(np.linalg.norm(direct, axis=0)[:3] > 1)
    np.testing.assert_allclose(double_single, direct, atol=2e-12, rtol=0)
    np.testing.assert_array_equal(double_single[:, 3], 0)


def test_trace_certificate_and_inverted_energy_order():
    # Lowest eigenvalue is a pure intruder, so projected selection must fall back.
    h = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.1], [0.0, 0.1, 4.0]])
    w, _ = la.low_roots(h, [1])
    assert w[0] == pytest.approx(np.linalg.eigvalsh(h)[1])
    with pytest.raises(ValueError, match="duplicate"):
        la.low_roots(h, [1, 1])
    with pytest.raises(ArithmeticError, match="residual"):
        la.check(np.array([float("nan")]), "residual")


def test_replay_identity_and_convergence(data):
    assert data["NIST_sha256"] == la.base.TSV_SHA
    root = Path(la.__file__).resolve().parents[2]
    for key in (
        "docs/nist_p0/la.py",
        "docs/nist_spin/la.py",
        "docs/nist_spin/la.json",
        "docs/non_xas/rixs.py",
    ):
        assert (
            data["source_sha256"][key]
            == hashlib.sha256((root / key).read_bytes()).hexdigest()
        )
    assert data["previous"]["max_TDA_change_eV"] < 1e-7
    main = data["ns100_100Ha"]
    assert main["commutator_Ha"] < 1e-9
    assert max(max(row.values()) for row in main["bridge"]) < 1e-9
    for name in la.MODELS:
        run = main[name]
        assert len(run["levels"]) == 12
        assert run["ground"]["reference_weight"] > 0.5
        assert run["ground"]["residual_Ha"] < 1e-9
        assert data["convergence"][name]["passed"]
        for row in run["levels"].values():
            assert row["residual_Ha"] < 1e-9
            assert row["clear"]
            assert sum(row["rank_weights"]) == pytest.approx(1.0, abs=1e-10)
            assert row["energy_eV"] == pytest.approx(
                row["relative_to_DF_eV"] - run["ground"]["shift_eV"], abs=1e-10
            )
            assert row["large_weight"] <= row["rank_weights"][1] + 1e-10
            for key in ("LS", "J1l", "jj"):
                assert sum(row[key].values()) == pytest.approx(
                    row["large_weight"], abs=1e-10
                )
        for control in data["controls"].values():
            assert control[name]["max_residual_Ha"] < 1e-9
            assert (
                max(
                    abs(v["energy_eV"] - control[name]["levels_eV"][k])
                    for k, v in run["levels"].items()
                )
                <= 0.01
            )
        assert len(run["score"]["errors_eV"]) == 6
        assert len(run["score"]["intervals"]) == 2
    ground = [main[name]["ground"]["shift_eV"] for name in la.MODELS]
    assert np.all(np.diff(ground) < 0)
    assert main["CAS"]["ground"]["rank_weights"][2] > 0


def test_film_replay_and_signed_interference(data):
    main = data["ns100_100Ha"]
    scans = la.compare_films(main)
    for name in la.MODELS:
        for branch in main[name]["decay"]["branches"]:
            assert branch["interference_fraction"] < 0
        assert scans["summary"][name] == pytest.approx(data["films"]["summary"][name])


def test_davidson_dense_and_relative_phase_agree():
    rng = np.random.default_rng(543)
    n = 36
    t = rng.normal(size=(n, n))
    h = np.diag(np.linspace(0.6, 3, n)) + 0.001 * (t + t.T)
    a, x = la.low_roots(h, [0, 1, 2])
    b, y = la.low_roots(h, [0, 1, 2], solver="dense")
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    np.testing.assert_allclose(x @ x.T, y @ y.T, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="solver"):
        la.low_roots(h, [0, 1], solver="bad")


def test_full_denominator_and_state_balance(data):
    main = data["ns100_100Ha"]
    ids = {la.base.label(k): k for j in range(1, 6) for k in la.base.jk_labels(j)}
    asd = {ids[k]: v for k, v in data["NIST_cm1"].items()}
    for name in la.MODELS:
        states = {ids[k]: v for k, v in main[name]["levels"].items()}
        score = la.base.score(states, asd)
        assert score["errors_eV"] == main[name]["score"]["errors_eV"]
        assert score["intervals"] == main[name]["score"]["intervals"]
        for j in range(1, 6):
            miss = sum(
                1 - v["lowest_f_weight"] for k, v in states.items() if k[-1] == j
            )
            assert miss < 0.5
    for name in ("CAS", "VSDT"):
        assert la.improved(main, data["convergence"], name)
        for k, v in main[name]["score"]["intervals"].items():
            assert abs(v["error_eV"]) < abs(
                main["TDA"]["score"]["intervals"][k]["error_eV"]
            )
    assert not la.improved(main, data["convergence"], "VSD")
    assert not la.improved(main, data["convergence"], "SD")
    assert main["VSD"]["score"]["mae_eV"] > main["VSDT"]["score"]["mae_eV"]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Six-line MAE still exceeds prior TDHF"
)
def test_outperform_previous_tdhf_on_all_three_metrics(data):
    prior = data["previous"]["scores"]["n45_TDHF"]
    now = data["ns100_100Ha"]["VSDT"]["score"]
    assert all(now[k] < prior[k] for k in ("mae_eV", "max_abs_eV", "interval_mae_eV"))


@pytest.mark.parametrize("name", ["CAS", "VSDT"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The predicted D1 is above the uncertainty interval in all four films",
)
def test_four_films_absolute_gate(data, name):
    assert data["films"]["summary"][name]["absolute_gate"]
