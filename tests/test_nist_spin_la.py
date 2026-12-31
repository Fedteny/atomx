"""La IV state identity, noncommuting response blocks and the ASD gate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from docs.nist_spin import la


def test_complete_multiplet_and_j1l_rotation_invariance():
    total = 0
    for j, n in enumerate([1, 3, 4, 3, 1], 1):
        jj, jk, ls, u, v = la.angular(j)
        total += n * (2 * j + 1)
        assert len(jj) == len(ls) == len(jk) == n
        np.testing.assert_allclose(u @ u.T, np.eye(n), atol=1e-13)
        np.testing.assert_allclose(v @ v.T, np.eye(n), atol=1e-13)
        for p, h in jj:
            for parent, k, _ in jk:
                if h == parent:
                    assert la.jk_coefficient(p, h, k, j, 0) == pytest.approx(
                        la.jk_coefficient(p, h, k, j, j), abs=1e-13
                    )
    assert total == 84


def test_triplet_projector_preserves_coherent_cross_terms():
    jj, _, ls, _, v = la.angular(2)
    coeff = v[ls.index((2, 1))]
    state = {
        ((100, 3 if p == 5 else -4), (5, 1 if h == 1 else -2)): c
        for (p, h), c in zip(jj, coeff, strict=True)
    }
    orb = {key: (np.array([1.0]),) for pair in state for key in pair}
    result = la.projections(2, state, orb, np.eye(1))
    assert result["LS"]["3D"] == pytest.approx(1.0)
    # Direct consistency with the archived RIXS LS convention.
    assert result["LS"] == pytest.approx(
        la.rixs.ls_weights(orb, np.eye(1), state, 1, 2)
    )
    key = next(iter(state))
    state[key] *= -1
    assert la.projections(2, state, orb, np.eye(1))["LS"]["3D"] < 0.5
    orbital = key[0]
    for p, h in state:
        if p == orbital:
            state[p, h] *= -1
    orb[orbital] = (np.array([-1.0]),)
    assert la.projections(2, state, orb, np.eye(1))["LS"]["3D"] < 0.5


def test_tdhf_matches_doubled_solver_for_noncommuting_blocks():
    a = np.array([[2.0, 0.23, -0.21], [0.23, 3.0, 0.7], [-0.21, 0.7, 6.0]])
    b = np.array([[0.39, -0.35, 0.04], [-0.35, -0.26, 0.29], [0.04, 0.29, 0.19]])
    assert np.linalg.norm(a @ b - b @ a) > 0.3
    w, x, y = la.tdhf(a, b)
    direct, dx, dy = la.rpa.solve_symmetric_rpa(a, b)
    np.testing.assert_allclose(w, direct, atol=2e-13, rtol=0)
    np.testing.assert_allclose(abs(dx.T @ x - dy.T @ y), np.eye(3), atol=2e-13)
    np.testing.assert_allclose(a @ x + b @ y, x * w, atol=2e-13, rtol=0)
    np.testing.assert_allclose(b @ x + a @ y, -y * w, atol=2e-13, rtol=0)
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        la.tdhf(np.eye(2), 2 * np.eye(2))


def test_tda_projects_out_the_backward_equation():
    # With B nonzero, a correct TDA vector is not a full TDHF eigenvector.
    p, h = (100, 3), (5, -2)
    orb = {k: (np.array([1.0]),) for k in (p, h)}
    a, b = np.array([[1.0]]), np.array([[0.3]])
    rows, (_, energy) = la.solve(1, [(p, h)], a, b, orb, np.eye(1), False)
    assert energy == pytest.approx(la.HARTREE_EV)
    assert rows[3, 3, 1]["residual_Ha"] < 1e-12
    rows, _ = la.solve(1, [(p, h)], a, b, orb, np.eye(1), True)
    assert rows[3, 3, 1]["energy_eV"] == pytest.approx(np.sqrt(0.91) * la.HARTREE_EV)


def test_asd_digest_and_missing_labels_rejected(tmp_path):
    path = tmp_path / "levels.tsv"
    path.write_text("La IV\n")
    with pytest.raises(ValueError, match="attachment"):
        la.read_asd(path)
    with pytest.raises(ValueError, match="incomplete"):
        la.score({}, {})


def test_j1l_matching_follows_channels_after_energy_inversion():
    jj, jk, _, u, _ = la.angular(2)
    pairs = [((100, 3 if p == 5 else -4), (5, 1 if h == 1 else -2)) for p, h in jj]
    orb = {key: (np.ones(1),) for pair in pairs for key in pair}
    for values in ([0.95, 1.2, 0.8], [1.2, 0.8, 0.95]):
        a = u.T @ np.diag(values) @ u
        rows, _ = la.solve(2, pairs, a, np.zeros_like(a), orb, np.eye(1), False)
        for key, energy in zip(jk, values, strict=True):
            assert rows[key]["energy_eV"] == pytest.approx(energy * la.HARTREE_EV)
            assert rows[key]["assigned_weight"] == pytest.approx(1.0)


def test_asd_preserves_empty_entries_and_signed_intervals():
    levels = {
        key: dict(energy_eV=20.0, clear=True)
        for j in range(1, 6)
        for key in la.jk_labels(j)
    }
    reference = {
        (3, 3, 1): 143354.7,
        (3, 3, 2): 145949.0,
        (3, 5, 3): 149927.1,
        (3, 5, 2): 160486.4,
        (3, 7, 3): 153339.1,
        (1, 5, 2): 175013.8,
        (1, 5, 3): None,
        (3, 7, 4): None,
    }
    result = la.score(levels, reference)
    assert len(result["errors_eV"]) == 6
    assert result["intervals"]["p3/2[3/2]"]["experiment_eV"] > 0
    assert result["intervals"]["p3/2[5/2]"]["experiment_eV"] < 0
    assert all(x["theory_eV"] == 0.0 for x in result["intervals"].values())
    assert la.label((1, 5, 3)) not in result["errors_eV"]
    with pytest.raises(ValueError, match="incomplete"):
        la.score(levels, reference | {(3, 3, 2): None})


def test_replay_multiplet_and_previous_rixs_baseline():
    path = Path(la.__file__)
    data = json.loads(path.with_suffix(".json").read_bytes())
    assert (
        data["source_sha256"][path.name]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert data["NIST_sha256"] == la.TSV_SHA
    prior = json.loads(Path(la.rixs.__file__).with_suffix(".json").read_bytes())
    main = data["ns100_100Ha"]
    for field in ("d1_eV", "splitting_eV", "ratio"):
        assert main["5p_TDA"]["decay"][field] == pytest.approx(
            prior["ns100"]["pf100"][field], abs=1e-8
        )
    for name in la.MODELS:
        levels = main[name]["levels"]
        assert len(levels) == 12
        assert len(main[name]["score"]["errors_eV"]) == 6
        for row in levels.values():
            assert row["residual_Ha"] < 1e-9
            for key in ("LS", "J1l", "jj"):
                assert sum(row[key].values()) == pytest.approx(
                    row["large_weight"], abs=1e-10
                )
    assert max(row["Y_norm2"] for row in main["n45_TDHF"]["levels"].values()) > 0
    for case in la.MODELS[:2]:
        assert la.rixs.summarize(data["films"]["scans"], case) == pytest.approx(
            data["films"]["summary"][case]
        )


def test_numerical_convergence_and_six_measured_labels():
    data = json.loads(Path(la.__file__).with_suffix(".json").read_bytes())
    for method in la.MODELS:
        score = data["ns100_100Ha"][method]["score"]
        assert score["all_six_clear"] and data["convergence"][method]["passed"]
        assert score["mae_eV"] == pytest.approx(
            np.mean(np.abs(list(score["errors_eV"].values())))
        )
        assert score["intervals"]["p3/2[5/2]"]["theory_eV"] < 0
    new = data["ns100_100Ha"]["n45_TDA"]["decay"]
    assert all(b["interference_fraction"] < 0 for b in new["branches"])
    for row in data["films"]["scans"].values():
        scores = row["scores"]
        for ref in ("5p_TDA", "LaAlO3_transfer"):
            assert scores["n45_TDA"]["absolute"]["r"] > scores[ref]["absolute"]["r"]
            assert scores["n45_TDA"]["absolute"]["R"] < scores[ref]["absolute"]["R"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The two fine-structure intervals worsen against 5p TDA",
)
def test_joint_atomic_gate():
    main = json.loads(Path(la.__file__).with_suffix(".json").read_bytes())[
        "ns100_100Ha"
    ]
    assert main["n45_TDHF"]["score"]["improved_all"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="All four absolute film D1 positions remain high",
)
def test_absolute_film_gate():
    films = json.loads(Path(la.__file__).with_suffix(".json").read_bytes())["films"]
    assert films["summary"]["n45_TDA"]["absolute_gate"]
