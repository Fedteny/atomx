"""Matched retarded Ca decay, irreducible vacancy vertices and radiative gates."""

import json

import numpy as np
import pytest
from scipy.integrate import quad_vec

from atomx.properties.transitions import causal_decay as cd
from atomx.properties.transitions import causal_pairs as pairs
from atomx.properties.transitions import causal_vertices as cv
from docs.nist_causal import ca as experiment
from docs.nist_causal import ca_dyson
from docs.nist_dynamics import ca


@pytest.mark.parametrize("z", [-8.3, -0.002, 1.7 + 0.03j, 2.3j, 1e4 + 3j])
def test_signed_stieltjes_against_independent_quadrature(z):
    """Quadrature of the *matrix measure*, including complex dispersion."""
    grid = np.array([0.01, 0.07, 0.21, 0.81, 2.3, 3.7])
    box = cd.LinearDensity(grid, np.ones_like(grid))
    a = np.random.default_rng(48).normal(size=(3, len(grid)))
    rho = a[:, None, :] * a[None, :, :] / np.gradient(grid)
    edges = np.r_[0, grid, 2 * grid[-1] - grid[-2]]
    vertices = np.concatenate((rho[:, :, :1], rho, np.zeros((3, 3, 1))), axis=2)

    def integrate(x):
        i = np.searchsorted(edges, x) - 1
        u = (x - edges[i]) / (edges[i + 1] - edges[i])
        g = (vertices[:, :, i] * (1 - u) + vertices[:, :, i + 1] * u) / (z - x)
        return np.array([g, -g / (z - x)])

    ref = quad_vec(integrate, 0, edges[-1], points=grid, epsrel=1e-11)[0]
    for d in (False, True):
        got = (a * cd.retarded_weights(box, z, derivative=d)) @ a.T
        np.testing.assert_allclose(got, ref[int(d)], atol=1e-11, rtol=3e-11)
        if not d:
            assert np.linalg.eigvalsh(-got.imag).min() >= -1e-10


def test_crossing_and_spectator_at_common_energy():
    e = np.array([0.03, 0.08, 0.16, 0.29, 0.45, 0.82])
    box = cd.LinearDensity(e, np.ones_like(e))
    a = np.random.default_rng(2).normal(size=(2, len(e)))
    p = np.array([[0.36, 0.48], [0.48, 0.64]])
    for t in (-0.8, 0.02, 0.08, 0.27):
        for proj, v in ((None, a), (p, a[:1])):
            old, loss = box.matrix([t, t], v, spectator=proj)
            new = cd.closed_shift(box, [t, t], v, spectator=proj)
            exact = (v * cd.retarded_weights(box, t)) @ v.T
            if proj is not None:
                exact = exact[0, 0] * proj
            np.testing.assert_allclose(old + new - 0.5j * loss, exact, atol=1e-10)
    z = np.array([-0.5, 0.12])
    cross = cd.closed_shift(box, z, a)
    diag = (a * cd.retarded_weights(box, z[0])).real @ a.T
    np.testing.assert_allclose(cross[0], diag[0] * [1, 0.5], atol=1e-12)
    assert cross[1, 1] == 0 and cross[0, 1] == cross[1, 0] != 0
    for invalid in [0, -1j, np.nan]:
        with pytest.raises(ValueError):
            cd.retarded_weights(box, invalid)
    with pytest.raises(ValueError):
        cd.retarded_weights(box, 0.08, derivative=True)
    with pytest.raises(ValueError):
        cd.closed_shift(box, [-1, 0], a)
    with pytest.raises(ValueError):
        cd.closed_shift(box, [-1, -2], a[:1], spectator=2 * p)


def test_high_frequency_and_retarded_derivative():
    e = np.array([0.008, 0.031, 0.13, 0.21, 0.88])
    b = cd.LinearDensity(e, np.ones_like(e))
    z = 1e9j
    area = np.gradient(np.r_[e, 2 * e[-1] - e[-2]])[:-1]
    area[0] = e[0] + (e[1] - e[0]) / 2
    expected = area / np.gradient(e)
    np.testing.assert_allclose(
        cd.retarded_weights(b, z) * z, expected, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        -cd.retarded_weights(b, z, derivative=True) * z * z, expected, atol=1e-8, rtol=0
    )
    t = np.array([-0.2, 0.005, 0.09, 0.221, 0.78, 0.98])
    fd = (cd.retarded_weights(b, t + 1e-6) - cd.retarded_weights(b, t - 1e-6)) / 2e-6
    np.testing.assert_allclose(
        cd.retarded_weights(b, t, derivative=True), fd, atol=2e-7, rtol=5e-8
    )


@pytest.mark.parametrize("label", ca.HOLES)
def test_irreducible_norm_for_every_donor(label):
    """Orthogonal magnetic projection matches an independent coupled 6j sum."""
    sig = ca.ang.csf_signature(ca.reference(label))
    h = next((n, k) for n, k, q in sig.pattern if q + 1 == 2 * abs(k))
    rng = np.random.default_rng(114)
    allrows = []
    test = {}
    for (count, _, _), csfs in ca.ionic_basis().items():
        if count == 0:
            continue
        fs = [ca.ang.csf_signature(c) for c in csfs]
        rows = cv.completion([sig], fs, ca.CORE)
        alt = cv.completion([sig], fs, ca.CORE, second=True)
        for k, (order, v) in rows.items():
            allrows.append((k, order, v))
            for item in order:
                test[item, k] = rng.normal(size=3)
        assert rows.keys() == alt.keys()
        for k, (order, v) in rows.items():
            for item in alt[k][0]:
                if (item, k) not in test:
                    test[item, k] = rng.normal(size=3)
            np.testing.assert_allclose(
                v @ np.stack([test[item, k] for item in order]),
                alt[k][1] @ np.stack([test[item, k] for item in alt[k][0]]),
                atol=1e-12,
            )
    ranks = ca.mbpt._allowed_k_range
    for b in (*ca.CORE, (4, -1)):
        for k in range(-5, 6):
            if k == 0:
                continue

            def radial(item, k=k):
                if (item, k) not in test:
                    test[item, k] = rng.normal(size=3)
                return test[item, k]

            direct = {
                j: radial((h, h, b, j))
                for j in ranks(h[1], h[1])
                if j in ranks(b[1], k)
            }
            exchange = {
                j: radial((h, b, h, j))
                for j in ranks(h[1], k)
                if j in ranks(b[1], h[1])
            }
            if not direct and not exchange:
                continue
            norm = ca.se._weights(h[1], b[1], h[1], k, direct, exchange, h == b)
            trace = (
                ca.se._scalar(h[1], b[1], direct, exchange, h == b)
                if b[1] == k
                else 0.0
            )
            actual = np.zeros(3)
            for r, cols, v in allrows:
                if r != k:
                    continue
                x = np.stack(
                    [
                        radial(item)
                        if sorted(item[1:3]) == sorted((h, b))
                        else np.zeros(3)
                        for item in cols
                    ]
                )
                actual += np.sum((v @ x) ** 2, axis=0)
            np.testing.assert_allclose(actual, norm - trace, atol=1e-11, rtol=1e-11)


def test_signed_cross_term_matches_full_five_electron_ci():
    """A shared daughter has one original double and one completed single.

    The 1s average field 1*D - X/2 vanishes for these synthetic integrals.
    Both J=0,1 daughter paths are required by the final 5-electron span.
    """
    core = ((1, -1), (2, -1))
    integrals = {
        ((1, 1), (3, 9)): 1.0,
        ((1, 3), (1, 9)): 2.0,
        ((1, 2), (3, 9)): 3.0,
        ((1, 9), (2, 3)): -4.0,
    }

    def radial(key):
        if key[0] != "r":
            return 0.0
        _, _, a, b, c, d = key
        pairs = sorted(tuple(sorted((u[0], v[0]))) for u, v in ((a, b), (c, d)))
        return integrals.get(tuple(pairs), 0.0)

    def csf(config, j):
        return next(
            ca.ang.csf_signature(c)
            for c in ca.enumerate_jj_csfs(config)
            if c.total_J2 == j
        )

    initial = [csf(q + " 3s2", 1) for q in ("1s1 2s2", "1s2 2s1")]
    targets = []
    combined = []
    for j in (0, 2):
        f = csf("1s1 2s2 3s1", j)
        targets.append(
            ca.ang.CSFSignature((*f.subshells, (9, -1, 1)), 1, (*f.coupling, (1, 1, 0)))
        )
        total = np.zeros(2)
        for method in (cv.completion, ca.decay.vertices):
            keys, matrix = method(initial, [f], core)[-1]
            total += matrix @ np.array(
                [radial(("r", rank, h, a, (9, -1), b)) for h, a, b, rank in keys]
            )
        assert total[0] * total[1] < 0
        combined.append(total)
    exact = ca.ang.exact_block_matrix(initial + targets, radial)
    np.testing.assert_allclose(exact[2:, :2], combined, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="mixed angular"):
        cv.completion(initial, [csf("1s1 2s2 3s1", j) for j in (0, 2)], core)


def test_real_dyson_branch_and_optical_identity():
    grid = np.array([0.01, 0.1, 0.18, 0.34, 0.45, 0.83])
    box = cd.LinearDensity(grid, np.ones_like(grid))
    y = np.random.default_rng(44).normal(size=(2, 2, len(grid))) * 0.005
    threshold = np.array([-0.4, 0.25])
    batches = [(None, None, box, None, threshold, y)]
    h = np.array([[0.01, 0.012], [0.012, 0.16]])
    e, v = np.linalg.eigh(h)
    probe = ca_dyson.solve(h, batches, e[0], v[:, 0])
    assert probe["trace"][-1][-1] < 1e-11
    assert 0 < probe["width_eV"] < 1
    assert probe["FD_error"] < 1e-7
    assert probe["optical"] < 1e-10
    with pytest.raises(ArithmeticError, match="ambiguous"):
        ca_dyson.tracked(np.diag([1.0, 2.0]), np.ones(2) / np.sqrt(2))


def snapshot():
    return json.loads(experiment.OUT.read_bytes())


def test_archive_integrity_and_controlled_photons():
    d = snapshot()
    out = experiment.validate(d)
    primary = out["scores"]["200"]
    assert primary["refined_3"]["mae_eV"] < out["NIST"]["mae_eV"]
    assert primary["refined_3"]["mae_eV"] < primary["previous_3"]["mae_eV"]
    assert abs(primary["restricted"]["errors_eV"]["splitting"]) > abs(
        primary["previous_3"]["errors_eV"]["splitting"]
    )
    assert out["outer_pass"] and out["ratio_pass"]
    tally = out["counts"]
    assert [
        sum(tally[f"200-{h}"][k] for h in ca.HOLES)
        for k in ("parents", "open", "closed", "crossing")
    ] == [1240, 176736, 503904, 1525]
    assert all(
        out["checks"][n]["fluorescence"] and out["checks"][n]["beta"]
        for n in ("160", "200")
    )
    roots = d["dyson"]["roots"]
    assert len(roots) == 30 and sum(len(r["probes"]) for r in roots.values()) == 82
    grid = d["photons"]["cases"]["200"]["spectra"]["refined_3"]["spectrum"]
    assert len(grid["density_per_eV"]) == 6001 and min(grid["density_per_eV"]) >= 0


def test_missing_daughter_probe_and_double_counting_are_rejected():
    d = snapshot()
    d["parts"]["table"]["channels"]["200-L2"]["roots"]["3"] -= 1
    with pytest.raises(ValueError, match="incomplete daughters"):
        experiment.check_space(
            d["parts"], json.loads(experiment.hub.reference.OUT.read_bytes())
        )
    with pytest.raises(ValueError, match="drift"):
        experiment.validate(d)
    d = snapshot()
    d["dyson"]["roots"]["200-L3-refined-3"]["probes"].pop(0)
    with pytest.raises(ValueError, match="probes"):
        experiment.validate(d)
    d = snapshot()
    d["photons"]["cases"]["200"]["audits"]["refined_3"]["L3"]["ledger_error_eV"] = 0.1
    with pytest.raises(ValueError, match="double counting"):
        experiment.validate(d)


@pytest.mark.xfail(strict=True, reason="4s² DC weight is fragmented in L1, L3 and M3")
def test_single_dc_hole_root():
    assert all(row["dc_unique"] for row in snapshot()["dyson"]["roots"].values())


@pytest.mark.xfail(strict=True, reason="Kβ moves by 10.793 meV between d2 and d3")
def test_same_space_convergence():
    assert experiment.validate(snapshot())["numerical"]


@pytest.mark.parametrize("gate", ["alpha", "widths"])
@pytest.mark.xfail(
    strict=True,
    reason="Kα splitting regresses against the prior reduction and both widths miss CaF2",
)
def test_experiment_contract(gate):
    assert experiment.validate(snapshot())["checks"]["200"][gate]


def test_projection_in_coupled_ion_coordinates():
    """Check signed pair-order covariance and the independent magnetic sum rule.

    Distinct principal quantum numbers at equal kappa and Pauli-restricted
    identical donors have different trace norms. Test both through f7/2.
    """
    rng = np.random.default_rng(913)
    rank = ca.mbpt._allowed_k_range
    for h in [-1, 1, -2, 2, -3, 3, -4]:
        for k in [-1, 1, -2, 2, -3, 3, -4]:
            for same in (False, True) if h == k else (False,):
                a = (6, h)
                b = a if same else (5, k)
                direct = {j: rng.normal(size=3) for j in rank(h, h) if j in rank(k, k)}
                exchange = (
                    direct if same else {j: rng.normal(size=3) for j in rank(h, k)}
                )
                y = pairs.projected_pair_elements(a, b, a, k, direct, exchange)
                z = pairs.projected_pair_elements(b, a, a, k, exchange, direct)
                target = ca.se._weights(
                    h, k, h, k, direct, exchange, same
                ) - ca.se._scalar(h, k, direct, exchange, same)
                u = sum((j + 1) * x * x for j, x in y.items()) / (2 * abs(h))
                np.testing.assert_allclose(u, target, atol=1e-10, rtol=1e-11)
                for j, x in y.items():
                    np.testing.assert_allclose(
                        z[j], (-1) ** (abs(h) + abs(k) - j // 2) * x, atol=1e-10
                    )
                if not same:
                    v = pairs.projected_pair_elements(a, b, (7, h), k, direct, exchange)
                    free = pairs.ion.pair_elements(h, k, h, k, direct, exchange, False)
                    for j, x in v.items():
                        np.testing.assert_array_equal(x, free[j])
    with pytest.raises(ValueError, match="identical"):
        pairs.projected_pair_elements((1, -1), (1, -1), (1, -1), -1, {0: 1.0}, {0: 2.0})
