"""Check core spin exchange by an independent small Fock-space construction."""

from itertools import product

import numpy as np
import pytest

from docs.nist_p0 import spin


def operator(mask, operations):
    sign = 1
    for site, create in operations:
        if bool(mask & (1 << site)) == create:
            return 0, 0
        sign *= (-1) ** ((mask & ((1 << site) - 1)).bit_count())
        mask ^= 1 << site
    return mask, sign


def fock_matrices(h, v):
    # Three spatial orbitals, the last singly occupied. Alpha before beta.
    states = [
        i | (j << 3) for i in (3, 5, 6) for j in (1, 2, 4) if bool(i & 4) != bool(j & 4)
    ]
    out = np.zeros((len(states), len(states)))
    plus = np.zeros((1, len(states)))
    for col, ket in enumerate(states):

        def add(ops, value, initial=ket, j=col):
            mask, sign = operator(initial, ops)
            if sign and mask in states:
                out[states.index(mask), j] += value * sign

        for p in range(3):
            end, sign = operator(ket, [(p + 3, False), (p, True)])
            if end == 7:
                plus[0, col] += sign
        for p, q in product(range(3), repeat=2):
            for a in (0, 3):
                add([(q + a, False), (p + a, True)], h[p, q])
                for r, s in product(range(3), repeat=2):
                    for b in (0, 3):
                        add(
                            [
                                (q + a, False),
                                (s + b, False),
                                (r + b, True),
                                (p + a, True),
                            ],
                            v[p, q, r, s] / 2,
                        )
    return out, plus.T @ plus


def test_projected_exchange_and_spin_residual():
    pytest.importorskip("pyscf")
    h = np.array([[-1, 0.1, 0.2], [0.1, -0.3, -0.03], [0.2, -0.03, -4.0]])
    rng = np.random.default_rng(655)
    x = rng.normal(size=(5, 3, 3)) * 0.09
    x += x.transpose(0, 2, 1)
    v = np.einsum("lpq,lrs->pqrs", x, x)
    expected, shift = fock_matrices(h, v)
    ci = spin.FixedCoreCI(h, v, 1, True)
    np.testing.assert_array_equal(ci.index, [2, 3, 4, 6, 7])
    hv, sv = zip(*(ci.action(z) for z in np.eye(5)), strict=True)
    np.testing.assert_allclose(np.stack(hv).T, expected, rtol=0, atol=2e-13)
    np.testing.assert_allclose(np.stack(sv).T, shift, rtol=0, atol=2e-13)
    assert np.max(abs(expected[0, 1:])) > 1e-5
    np.testing.assert_allclose(shift @ expected, expected @ shift, atol=1e-13)
    d = np.diag(ci.preconditioner)
    np.testing.assert_allclose(d @ shift, shift @ d, atol=1e-13)
    eig, u = np.linalg.eigh(shift)
    doublet = u[:, eig < 1e-9]
    exact = np.linalg.eigvalsh(doublet.T @ expected @ doublet)[0]
    full, state = ci.solve(0, expected[ci.reference, ci.reference])
    alpha_only = expected[1:, 1:]
    eig, rot = np.linalg.eigh(shift[1:, 1:])
    singlets = rot[:, eig < 1e-10]
    assert singlets.shape == (4, 3)
    vh, vv, offset = spin.singlet_projection(h, v, 0)
    vc = spin.FixedCoreCI(vh, vv, 1, False)
    hval = np.column_stack([vc.action(x)[0] for x in np.eye(4)]) + offset * np.eye(4)
    np.testing.assert_allclose(
        singlets.T @ (alpha_only - hval) @ singlets, 0, atol=2e-13
    )
    channels = spin.spin_channels(full, 1, 2)
    assert channels["valence_triplet"] == pytest.approx(
        1.5 * abs(full[0, 2]) ** 2, abs=1e-11
    )
    assert channels["valence_triplet"] > 0
    assert state["energy_Ha"] == pytest.approx(exact, abs=1e-12)
    with pytest.raises(AssertionError):
        ci.solve(0, 0)


def test_removal_overlap_with_relaxed_spectators():
    pytest.importorskip("pyscf")
    e = np.eye(5)
    source = spin.Space(e[:, 0:1], e[:, 1:4], 1, True)
    final = spin.Space(0.8 * e[:, 0:1] + 0.6 * e[:, 4:5], e[:, 1:4], 1, True)
    neutral = np.zeros((2, 2))
    neutral[0, 0] = 1
    ion = np.zeros((3, 3))
    ion[1, 0] = 1
    np.testing.assert_allclose(spin.sudden(source, source, e, neutral, ion), (1.0, 1.0))
    # A doubly occupied spectator gives two orbital overlap factors in amplitude.
    np.testing.assert_allclose(
        spin.sudden(source, final, e, neutral, ion), (0.8**4, 0.8**4)
    )
    with pytest.raises(ValueError):
        source.target(e, e[:, 0])


def test_nonorthogonal_removal_against_spin_orbital_minors():
    pytest.importorskip("pyscf")
    from scipy.linalg import block_diag

    # Nonorthogonal AO representation with different relaxed orbitals and
    # off-diagonal CI amplitudes in both spin sectors of the ion.
    rng = np.random.default_rng(8571)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    change = 3 * np.eye(4) + rng.normal(size=(4, 4))
    f = np.linalg.solve(change, q)
    i = np.linalg.inv(change)
    source = spin.Space(i[:, :1], i[:, 1:], 1, True)
    final = spin.Space(f[:, :1], f[:, 1:], 1, True)
    neutral = np.array([[0.3, -0.4], [-0.4, -0.3]]) / np.sqrt(0.5)
    ion = np.array([[0.0, 0.0, -0.7], [0.1, 0.5, 0.0], [-0.2, 0.3, 0.0]])
    ion /= np.linalg.norm(ion)
    cross = block_diag(q.T, q.T)
    occupied = [(1, 2), (1, 3), (2, 3)]
    expected = np.zeros_like(ion)
    for a, b in np.argwhere(ion != 0):
        row = [0, *occupied[a], 4, b + 5]
        for x, y in product(range(2), repeat=2):
            col = [0, x + 1, 3, 4, y + 5]
            expected[a, b] += neutral[x, y] * np.linalg.det(cross[np.ix_(row, col)])
    np.testing.assert_allclose(
        spin.sudden(source, final, change.T @ change, neutral, ion),
        [np.vdot(ion, expected) ** 2, np.vdot(expected, expected)],
        atol=1e-12,
        rtol=0,
    )


@pytest.fixture
def archive():
    import json
    from pathlib import Path

    return json.loads(Path(spin.__file__).with_suffix(".json").read_text())


def check_root(root, n, k, ref, hole):
    from math import comb

    dim = comb(n, k) ** 2
    if hole:
        dim += comb(n, k + 1) * comb(n, k - 1)
        assert root["fixed_1s"] == pytest.approx(1.0, abs=1e-9)
    else:
        assert root["fixed_1s"] is None
    assert root["dimension"] == dim
    assert root["orbitals"] == n + int(hole)
    assert root["electrons"] == [k + int(hole), k]
    assert root["s2"] == pytest.approx(0.75 if hole else 0, abs=1e-7)
    assert root["spin_residual"] <= 1e-7
    assert root["residual_Ha"] <= 1e-7
    assert root["norm_error"] <= 1e-9
    assert 0.0 <= root["reference_weight"] <= 1.0
    assert root["reference_Ha"] == ref
    assert root["correlation_eV"] <= 1e-7
    assert root["correlation_eV"] == pytest.approx(
        (root["energy_Ha"] - ref) * spin.EV, abs=1e-10
    )


def test_archived_neutrals_and_holes(archive):
    assert not archive["failures"]
    assert set(archive["runs"]) == {"heavy_s", "uncontracted"}
    assert archive["timing"]["rss_bound_MiB"] < 8192
    for basis, run in archive["runs"].items():
        assert set(run) == {"ozone", "nitrogen"}
        for name, natoms in (("ozone", 3), ("nitrogen", 2)):
            neutral = run[name]["initial"]
            sites = run[name]["sites"]
            assert [s["atom_index"] for s in sites] == list(range(natoms))
            for center in [neutral, *sites]:
                assert center["nao"] == (37 if basis == "heavy_s" else 46) * natoms
                assert center["gradient_Ha"] <= 1e-5
                assert center["orthogonality"] <= 1e-7
                assert abs(center["trace_DS"] - center["n_electrons"]) <= 1e-7
                for p in center["projectors"].values():
                    assert p["gap"] > 1e-4
            for key, n in (("2s2p", 4 * natoms), ("2p", 3 * natoms)):
                k = n - 3
                check_root(neutral["cas"][key], n, k, neutral["energy_Ha"], False)
                for s in sites:
                    assert s["initial_gap"] >= 0.5
                    assert (
                        min(s["initial_weight"], s["overlap"], s["final_weight"]) >= 0.9
                    )
                    for m, field in [("frozen", "frozen_Ha"), ("relaxed", "energy_Ha")]:
                        r = s["cas"][key][m]
                        check_root(r, n, k, s[field], True)
                        assert r["valence_triplet"] == pytest.approx(
                            1.5 * r["core_beta"], abs=1e-7
                        )
                        assert (
                            0
                            <= r["beta_removal_weight"]
                            <= r["source_norm"] + 1e-8
                            <= 1 + 2e-8
                        )
                        if m == "frozen":
                            assert r["source_norm"] == pytest.approx(1, abs=1e-8)
                        elif key == "2s2p":
                            v = r["valence_singlet_only"]
                            check_root(v, n, k, s[field], False)
                            assert r["energy_Ha"] <= v["energy_Ha"] + 1e-7


def test_replay_and_reject_incomplete(archive):
    import json

    score = spin.summarize(archive)
    assert json.loads(json.dumps(score, allow_nan=False)) == archive["score"]
    assert score["experiment_eV"] == [546.44, 541.75, 409.93]
    a = score["results"]["heavy_s"]
    assert a["primary_accuracy"] and a["improved_vs_HF"] and a["improved_vs_SCAN"]
    for b in score["results"].values():
        d = b["spin_coupling_lowering_eV"]
        assert 0 < d[1] < d[0] and not b["terminal_larger"]
        core_shift = (
            b["methods"]["relaxed_2s2p"]["splitting_eV"]
            - b["singlet_only"]["splitting_eV"]
        )
        assert core_shift == pytest.approx(d[1] - d[0], abs=1e-12)
    np.testing.assert_allclose(
        a["methods"]["relaxed_2s2p"]["binding_eV"],
        [546.317721, 541.694443, 410.147532],
        rtol=0,
        atol=1e-6,
    )
    assert (
        score["results"]["uncontracted"]["methods"]["relaxed_2s2p"]["identity_pass"]
        is False
    )
    assert max(map(abs, score["basis_change_eV"])) > 0.4
    archive["runs"]["heavy_s"]["ozone"]["sites"].pop()
    with pytest.raises(ValueError, match="assignments"):
        spin.summarize(archive)
    archive["failures"]["uncontracted"] = "solver failed"
    with pytest.raises(ValueError, match="incomplete"):
        spin.summarize(archive)
    with pytest.raises(ValueError, match="inequivalent"):
        spin.metrics([1.0, 2.0, 2.03, 4.0, 4.0], np.ones(3))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="2s correlation changes the terminal binding energy by more than 0.05 eV",
)
def test_valence_space_stability(archive):
    assert spin.summarize(archive)["results"]["heavy_s"]["space_stable"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Frozen O3 terminal pole weight is below 0.50",
)
def test_frozen_main_pole(archive):
    assert spin.summarize(archive)["results"]["heavy_s"]["methods"]["frozen_2s2p"][
        "identity_pass"
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Full decontraction shifts binding energies by up to 0.407 eV and the terminal pole drops below 0.50",
)
def test_decontraction_stability(archive):
    assert spin.summarize(archive)["basis_stable"]
