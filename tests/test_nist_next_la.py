"""Signed contractions and comparisons of the La IV external-pair calculation."""

import hashlib
import json
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from docs.nist_next import la


@pytest.fixture(scope="module")
def toy():
    """Small common radial basis with asymmetric, non-diagonal Slater integrals."""
    ns = 26
    df = la.base.DFSolver(
        Z=57,
        subshells=[la.base.Subshell(1, -1, 2)],
        ns=ns,
        ks=7,
        r_max=30,
        nuclear="point",
    )
    rng = np.random.default_rng(713)
    holes = (*la.ci.P, (4, 2))
    active = (*la.ci.F, (100, 2), (100, -1))
    pool = (*active, (101, 2), (102, 2), (101, -1), (101, 3))
    eps = {key: -2.7 - i * 0.05 for i, key in enumerate(holes)}
    eps.update({key: -0.45 + i * 0.12 for i, key in enumerate(pool)})
    orb = {}
    for key in eps:
        x = rng.normal(size=(2, ns)) * 0.17
        x[:, 0] = x[:, -1] = 0
        orb[key] = tuple(x)
    layout = {k: [key for key in pool if key[1] == k] for _, k in active}
    get = la.pair_integrals(orb, df.bsp_data, layout)
    return orb, df.bsp_data, eps, holes, active, layout, get


def test_explicit_spectator_with_pauli_blockage(toy):
    _, _, eps, holes, active, layout, get = toy
    terms = la.external(eps, layout, get, holes=holes, active=active)
    direct = la.direct_triples(eps, layout, get, holes, active)
    cross = sum(t["cross"] for t in terms.values())
    blocked = sum(t["particle"] + t["hole"] for t in terms.values())
    assert np.linalg.norm(cross) > 1e-9
    assert np.linalg.norm(direct - np.diag(np.diag(direct))) > 1e-10
    np.testing.assert_allclose(blocked + cross, direct, rtol=0, atol=1e-10)


def test_both_radial_sectors_against_unordered_scalar_pairs(toy):
    """Independently sum all allowed pairs, without angular or radial batching."""
    orb, data, eps, holes, active, layout, get = toy
    la.ci.matrix._reset_memo()

    @cache
    def direct(a, b, i, j):
        return sum(
            c
            * la.ci.matrix._rk(
                *orb[a[:2]], *orb[i[:2]], *orb[b[:2]], *orb[j[:2]], data, k
            )
            for k, c in la.two_body_angular(*a[1:], *b[1:], *i[1:], *j[1:])
        )

    def eri(a, b, i, j):
        return direct(a, b, i, j) - direct(a, b, j, i)

    def en(a):
        return eps[a[:2]]

    terms = la.external(eps, layout, get, holes=holes, active=active)
    terms["free"] = la.free_pairs(orb, data, eps, layout, holes=holes)
    expect = {
        tag: dict(doubles=np.zeros((12, 12)), ground_Ha=0.0, hole=np.zeros(12))
        for tag in terms
    }
    virtual = la.spins([key for keys in layout.values() for key in keys])
    omega = np.array([en(p) - en(k) for p, k in la.TARGETS])
    for i, j in combinations(la.spins(holes), 2):
        core = i[:2] in la.CORE or j[:2] in la.CORE
        for a, b in combinations(virtual, 2):
            if a[2] + b[2] != i[2] + j[2]:
                continue
            count = int(a[:2] in active) + int(b[:2] in active)
            if not core and count == 2:
                continue
            tag = "free" if not count else "core" if core else "outer"
            w = expect[tag]
            cost = en(a) + en(b) - en(i) - en(j)
            ground = -(eri(a, b, i, j) ** 2) / cost
            w["ground_Ha"] += ground
            v = np.zeros(12)
            for t, (p, k) in enumerate(la.TARGETS):
                if i == k:
                    v[t] += eri(a, b, p, j)
                    w["hole"][t] -= ground
                if j == k:
                    v[t] -= eri(a, b, p, i)
                    w["hole"][t] -= ground
                if a == p:
                    v[t] -= eri(k, b, i, j)
                if b == p:
                    v[t] += eri(k, a, i, j)
            w["doubles"] += np.outer(v, v / (omega - cost))
    for tag, exp in expect.items():
        term = terms[tag]
        m = exp["doubles"]
        assert np.linalg.norm(m) > 1.0e-10
        np.testing.assert_allclose(
            term["doubles"], 0.5 * (m + m.T), rtol=0, atol=1.0e-10
        )
        np.testing.assert_allclose(
            np.diag(term["hole"]), exp["hole"], rtol=0, atol=1.0e-10
        )
        assert term["ground_Ha"] == pytest.approx(exp["ground_Ha"], abs=1.0e-10)


def test_reject_bad_denominator_and_mixed_j():
    with pytest.raises(ArithmeticError, match="intruder"):
        la.gram(np.eye(3), np.array([[-1.0, 0.0, -1.0]]))
    h = np.zeros((12, 12))
    h[0, 0] = 1
    with pytest.raises(ArithmeticError, match="inter-J"):
        la.angular_blocks(h)
    with pytest.raises(ValueError, match="radial"):
        la.particles({(101, 3): 0.0}, 1.0)


@pytest.fixture(scope="module")
def data():
    return json.loads(Path(la.__file__).with_suffix(".json").read_bytes())


def test_source_and_identity(data):
    assert data["NIST_sha256"] == la.base.TSV_SHA
    root = Path(la.__file__).resolve().parents[2]
    for key in (
        "docs/nist_next/la.py",
        "docs/nist_p0/la.py",
        "docs/nist_p0/la.json",
        "docs/nist_spin/la.py",
        "docs/non_xas/rixs.py",
    ):
        assert (
            data["source_sha256"][key]
            == hashlib.sha256((root / key).read_bytes()).hexdigest()
        )
    assert max(max(v.values()) for v in data["previous"].values()) < 1e-7
    m = data["ns100_100Ha"]
    assert m["triple_check"]["error_Ha"] < 1e-9
    assert m["triple_check"]["cross_norm_Ha"] > 1e-5
    for stage, terms in m["external"].items():
        assert terms["min_denominator_magnitude_Ha"] > 0
        assert terms["inter_J_Ha"] < 1e-9
        h = sum(np.asarray(u) for u in terms["terms_eV"].values())
        blocks, _ = la.angular_blocks(h)
        for j, v in blocks.items():
            np.testing.assert_allclose(
                v, terms["blocks_eV"][str(j)], rtol=0, atol=1e-10
            )
        if stage == "two_free":
            assert np.max(np.abs(terms["terms_eV"]["cross"])) == 0


def test_full_multiplet_and_common_energy(data):
    m = data["ns100_100Ha"]
    ids = {la.base.label(k): k for j in range(1, 6) for k in la.base.jk_labels(j)}
    asd = {ids[k]: x for k, x in data["NIST_cm1"].items()}
    for case in la.MODELS:
        model = m[case]
        assert data["convergence"][case]["passed"]
        assert len(model["levels"]) == 12
        levels = {ids[k]: v for k, v in model["levels"].items()}
        assert la.base.score(levels, asd) == model["score"]
        assert len(model["score"]["errors_eV"]) == 6
        for row in levels.values():
            assert row["clear"] and row["residual_Ha"] < 1.0e-9
            assert row["energy_eV"] == pytest.approx(
                row["with_common_eV"] - model["ground_with_common_eV"], abs=1.0e-10
            )
        for control in data["controls"].values():
            assert control["triple_check"]["error_Ha"] < 1.0e-9
            assert control[case]["max_residual_Ha"] < 1.0e-9
            assert (
                max(
                    abs(row["energy_eV"] - control[case]["levels_eV"][k])
                    for k, row in model["levels"].items()
                )
                < 0.01
            )
    assert all(
        m[name]["dims"] == m["VSDT"]["dims"] for name in ("outer", "core", "two_free")
    )
    assert abs(m["two_free"]["score"]["intervals"]["p3/2[5/2]"]["error_eV"]) < 0.06


def test_film_replay_and_gas_regression(data):
    m = data["ns100_100Ha"]
    films = la.compare_films(m)
    assert films.keys() == data["films"].keys()
    for key, scan in films["scans"].items():
        old = data["films"]["scans"][key]
        assert old["data_sha256"] == scan["data_sha256"]
        for name in scan["scores"]:
            assert scan["scores"][name]["absolute"] == pytest.approx(
                old["scores"][name]["absolute"]
            )
    for case in la.MODELS:
        assert m[case]["coherent_pf"]["nearest_eV"] > 1
        assert m[case]["coherent_pf"]["residual"] < 1.0e-9
        assert all(z["interference_fraction"] < 0 for z in m[case]["decay"]["branches"])
        if case not in ("TDA", "VSDT"):
            for prior in ("TDA", "VSDT"):
                c = la.comparison(m, films, data["convergence"], case, prior)
                assert c == data["comparisons"][case][prior]
    assert data["comparisons"]["core"]["VSDT"]["both"]
    assert data["comparisons"]["core"]["TDA"]["atomic"]
    assert data["comparisons"]["two_free"]["VSDT"]["atomic"]
    assert m["core"]["coherent_pf"]["ratio"] > 10 * m["core"]["decay"]["ratio"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The four raw-window R values do not improve against TDA",
)
def test_improve_every_film_over_tda(data):
    assert data["comparisons"]["core"]["TDA"]["films"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Only one film is within the reported absolute D1 uncertainty",
)
def test_absolute_peak_gate(data):
    assert data["films"]["summary"]["core"]["absolute_gate"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Two free particles improve gas energies but not the film spectrum",
)
def test_transfer_to_film_survives_complete_external_pair_space(data):
    assert data["comparisons"]["two_free"]["VSDT"]["films"]
