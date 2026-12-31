"""Independent finite determinant expansions and CORE65 spin diagnostics."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import eval_jacobi, roots_jacobi

from atomx.properties.spin_projection import project_collinear


def fock_weights(a, b):
    """Build S- S+ in the fixed-M sector of an orthonormal spin-orbital basis."""
    n, na = a.shape
    nb = b.shape[1]
    states = list(product(combinations(range(n), na), combinations(range(n), nb)))
    upper = list(
        product(combinations(range(n), na + 1), combinations(range(n), nb - 1))
    )
    amplitudes = np.array(
        [np.linalg.det(a[list(i)]) * np.linalg.det(b[list(j)]) for i, j in states]
    )
    amplitudes /= np.linalg.norm(amplitudes)
    raise_spin = np.zeros((len(upper), len(states)))
    for col, (ia, ib) in enumerate(states):
        for j, site in enumerate(ib):
            if site in ia:
                continue
            pos = sum(k < site for k in ia)
            final = (tuple(sorted((*ia, site))), ib[:j] + ib[j + 1 :])
            raise_spin[upper.index(final), col] = (-1) ** (na + j + pos)
    m = (na - nb) / 2
    eig, v = np.linalg.eigh(
        raise_spin.T @ raise_spin + m * (m + 1) * np.eye(len(states))
    )
    spin2 = np.rint(np.sqrt(1 + 4 * eig) - 1).astype(int)
    weights = abs(v.conj().T @ amplitudes) ** 2
    return [weights[spin2 == s].sum() for s in range(abs(na - nb), na + nb + 1, 2)]


@pytest.mark.parametrize("na,nb", [(2, 2), (3, 2), (2, 3), (3, 1)])
def test_complex_nonorthogonal_metric_against_fock_basis(na, nb):
    rng = np.random.default_rng(274)

    def rand(n, m):
        return rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))

    a, b = rand(5, na), rand(5, nb)
    basis = rand(5, 5) + 5 * np.eye(5)
    ref = fock_weights(a, b)
    # Change both the AO coordinates and the occupied-orbital gauges.
    p = project_collinear(
        np.linalg.solve(basis, a @ rand(na, na)),
        np.linalg.solve(basis, b @ rand(nb, nb)),
        basis.conj().T @ basis,
    )
    np.testing.assert_allclose(p.probabilities, ref, atol=1e-11, rtol=0)
    assert p.twice_spin == tuple(range(abs(na - nb), na + nb + 1, 2))
    qa, qb = np.linalg.qr(a)[0], np.linalg.qr(b)[0]
    overlap = qa.conj().T @ qb
    m = (na - nb) / 2
    assert p.spin_squared == pytest.approx(
        m * (m + 1) + nb - np.sum(abs(overlap) ** 2), abs=1e-11
    )
    for theta in (0.12, 1.4, np.pi, 4.6, 2 * np.pi):
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        direct = np.linalg.det(
            np.block(
                [[np.eye(na) * c, -s * overlap], [s * overlap.conj().T, np.eye(nb) * c]]
            )
        )
        d = abs(na - nb)
        wigner = c**d * sum(
            weight * eval_jacobi(j, 0, d, np.cos(theta))
            for j, weight in enumerate(p.probabilities)
        )
        np.testing.assert_allclose(
            [p.rotation_overlap(theta), wigner], direct, atol=1e-11, rtol=0
        )


def test_spin_limits():
    eye = np.eye(6)
    for na, nb in ((0, 0), (4, 0), (0, 3), (4, 4), (3, 1)):
        p = project_collinear(eye[:, :na], eye[:, :nb])
        assert p.probabilities == (1.0,) + (0.0,) * min(na, nb)
    assert project_collinear(eye[:, :1], eye[:, 1:2]).probabilities == pytest.approx(
        (0.5, 0.5)
    )
    assert project_collinear(eye[:, :2], eye[:, 2:3]).probabilities == pytest.approx(
        (2 / 3, 1 / 3)
    )
    assert project_collinear(eye[:, :3], eye[:, 3:]).probabilities == pytest.approx(
        (0.25, 0.45, 0.25, 0.05)
    )


@pytest.mark.parametrize(
    "alpha,beta,metric",
    [
        ([[1], [1]], [[1]], None),
        ([[np.nan], [1]], [[1], [1]], None),
        ([[1, 1], [1, 1]], [[1], [1]], None),
        ([[1], [1]], [[1], [1]], [[1, 0], [0, 0]]),
        ([[1], [1]], [[1], [1]], [[1, 1j], [1j, 1]]),
        ([[1], [1]], [[1], [1]], [[1, 0], [0, -1]]),
    ],
)
def test_reject_invalid(alpha, beta, metric):
    with pytest.raises(ValueError):
        project_collinear(alpha, beta, metric)


def test_equal_s2_distinct_higher_spin_weights():
    # Three alpha orbitals and two beta orbitals. The principal-angle
    # deficits (1,0) and (1/2,1/2) have identical sums but different tails.
    eye = np.eye(5)
    alpha = eye[:, :3]
    one = project_collinear(alpha, eye[:, [0, 4]])
    two = project_collinear(alpha, (eye[:, :2] + eye[:, 3:]) / np.sqrt(2))
    assert one.spin_squared == pytest.approx(two.spin_squared, abs=1e-14)
    assert one.probabilities[2] == 0
    assert two.probabilities[2] == pytest.approx(0.025, abs=1e-14)


def test_large_orthogonal_spaces_no_factorials_or_sector_pruning():
    n = 96
    a, b = np.split(np.eye(2 * n), 2, axis=1)
    p = project_collinear(a, b)
    assert len(p.twice_spin) == n + 1
    assert sum(p.probabilities) == pytest.approx(1, abs=1e-14)
    assert p.probabilities[0] == pytest.approx(1 / (n + 1), abs=1e-14)
    assert p.probabilities[-1] > 0
    assert p.spin_squared == pytest.approx(n, abs=1e-11)


def archived():
    import json
    from pathlib import Path

    from docs.nist_spin import spin

    return json.loads(Path(spin.__file__).with_suffix(".json").read_text())


def check_spin(result, n, pure):
    na, nb = (n + 1) // 2, n // 2
    q = np.array(result["principal_cosines"])
    assert len(q) == nb and np.all((q >= 0) & (q <= 1))
    # A canonical pair of occupied spaces with the recorded principal angles.
    a = np.eye(n)[:, :na]
    b = a[:, :nb] * q + np.eye(n)[:, na:] * np.sqrt((1 - q) * (1 + q))
    calc = project_collinear(a, b)
    assert list(calc.twice_spin) == result["twice_spin"]
    weights = np.array(result["weights"])
    assert weights.min() >= 0 and abs(weights.sum() - 1) < 1e-11
    np.testing.assert_allclose(calc.probabilities, weights, atol=1e-11, rtol=0)
    # Independent angular integration. After factoring out u**(d/2), the
    # product with the Jacobi test polynomial has degree at most 2*n_beta.
    d = na - nb
    x, w = roots_jacobi(nb + 1, 0, d)
    kernel = np.prod(q**2 + (1 - q**2) * (1 + x[:, None]) / 2, axis=1)
    integral = [
        (2 * j + d + 1) * (w * kernel) @ eval_jacobi(j, 0, d, x) / 2 ** (1 + d)
        for j in range(nb + 1)
    ]
    np.testing.assert_allclose(integral, weights, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        calc.spin_squared,
        [result[k] for k in ("s2", "solver_s2", "overlap_s2")],
        atol=1e-7,
        rtol=0,
    )
    assert 0 <= result["rotation_error"] <= 1e-11
    if pure:
        assert weights[0] >= 1 - 1e-11


def test_complete_spin_trial():
    from docs.nist_spin import spin

    data = archived()
    score = spin.summarize(data)
    assert score["failed_spin"] == 8
    assert score["maximum_energy_drift_Ha"] <= 1e-7
    assert len(score["sites"]) == 23
    for rec in data["molecules"].values():
        n = rec["initial"]["n_electrons"]
        check_spin(rec["initial"]["spin"], n, True)
        for row in rec["sites"]:
            for key in ("UKS", "ROKS"):
                v = row[key]
                assert 0 <= v["gradient_Ha"] <= 1e-5 and 0 <= v["orthogonality"] <= 1e-7
                assert all(
                    0.9 <= v[k] <= 1 + 1e-7
                    for k in ("alpha_occupied", "beta_overlap", "beta_site")
                )
                np.testing.assert_allclose(
                    v["trace_DS"], [n // 2, n // 2 - 1], rtol=0, atol=1e-7
                )
                check_spin(v["spin"], n - 1, key == "ROKS")
    for k in ("UKS", "ROKS"):
        assert score["metrics"][k] == pytest.approx(
            data["score"]["metrics"][k], abs=1e-10
        )
    data["molecules"]["nitrogen"]["sites"].pop()
    with pytest.raises(ValueError, match="missing"):
        spin.summarize(data)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Eight UKS core holes fail the doublet S² gate",
)
def test_uks_spin_gate():
    assert all(h["spin_pass"] for h in archived()["score"]["sites"])


def test_o2_frozen_spin_statistical_limit():
    # Ideal 16-electron triplet. Orbital zero is the selected closed 1s,
    # six paired spectators and two open alpha valence orbitals remain.
    a = np.eye(9)
    b = a[:, :7]
    assert project_collinear(a, b).spin_squared == pytest.approx(2)
    alpha_removed = project_collinear(a[:, 1:], b)
    beta_removed = project_collinear(a, b[:, 1:])
    assert alpha_removed.twice_spin[:2] == (1, 3)
    assert alpha_removed.probabilities[:2] == pytest.approx([2 / 3, 1 / 3])
    assert beta_removed.twice_spin[0] == 3
    assert beta_removed.probabilities[0] == pytest.approx(1)
    # Equal, incoherent core spin channels and no other energy-dependent factors.
    doublet = alpha_removed.probabilities[0] / 2
    quartet = (alpha_removed.probabilities[1] + beta_removed.probabilities[0]) / 2
    assert doublet + quartet == pytest.approx(1)
    assert quartet / doublet == pytest.approx(2)
