"""Independent matrix Dyson checks for the Ce attachment probe, in Hartree."""

import numpy as np
import pytest

from docs.branch_physics import ce_roots


@pytest.mark.parametrize("signed", [False, True])
def test_hermitian_star_roots_weights_and_polar_reduction(signed):
    energy = np.array([-0.26, 0.13, 0.41])
    poles = np.array([-1.3, -0.91, 1.05, 1.6])
    coupling = np.array(
        [
            [0.25, -0.22, 0.13, 0.16],
            [0.18, 0.24, -0.35, 0.15],
            [-0.05, 0.18, 0.08, 0.12],
        ]
    )
    lower, upper = poles[1:3]
    # Eliminating the satellite block gives precisely G (x - D)^-1 G.T.
    star = np.block([[np.diag(energy), coupling], [coupling.T, np.diag(poles)]])
    values, states = np.linalg.eigh(star)
    keep = (lower < values) & (values < upper)
    roots = values[keep]
    assert len(roots) == len(energy)
    projected = states[: len(energy), keep]
    weights = np.sum(projected**2, axis=0)
    # Normalize each orbital before symmetric orthogonalization. Satellite
    # leakage makes the projected columns nonorthogonal and Z nonuniform.
    orbitals = projected / np.sqrt(weights)
    gram = orbitals.T @ orbitals
    assert abs(gram[0, 1]) > 0.01 and np.ptp(weights) > 0.1
    d, v = np.linalg.eigh(gram)
    q = orbitals @ (v / np.sqrt(d)) @ v.T
    expected = (q * roots) @ q.T - np.diag(energy)
    assert abs(expected[0, 2]) > 0.05

    pieces = [(poles[::3], coupling[:, ::3], coupling[:, ::3])]
    g = coupling[:, 1:3]
    negative = np.zeros(2)
    if signed:
        # Each coincident pair sym[(g+h)(g-h).T] + h h.T adds to g g.T.
        # The diagnostic must still count the negative part before grouping.
        h = np.array([[0.15, -0.07], [0.19, 0.18], [-0.11, 0.06]])
        pieces.extend([(poles[1:3], g + h, g - h), (poles[1:3], h, h)])
        for k, (a, b) in enumerate(zip(g.T, h.T, strict=True)):
            eig = np.linalg.eigvalsh(np.outer(a, a) - np.outer(b, b))
            negative[k] = -eig[eig < 0].sum()
        assert np.all(negative > 0)
    else:
        pieces.append((poles[1:3], g, g))

    matrix, report = ce_roots.effective(energy, pieces, lower, upper)
    np.testing.assert_allclose(matrix, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(report["root_Ha"], roots, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        report["quasiparticle_weight"], weights, atol=1e-12, rtol=0
    )
    assert max(report["residual_Ha"]) < 1e-12
    assert report["minimum_singular"] == pytest.approx(np.sqrt(d.min()), abs=1e-12)
    distance = np.array([roots[0] - lower, upper - roots[-1]])
    assert report["margin_Ha"] == pytest.approx(distance.min(), abs=1e-12)
    assert report["n_poles"] == (6 if signed else 4)
    assert report["negative_trace_bound_Ha2"] == pytest.approx(
        negative.sum(), abs=1e-12
    )
    bound = 1 - negative @ (1 / distance**2)
    assert report["central_metric_lower_bound"] == pytest.approx(bound, abs=1e-12)


def test_signed_poles_bound_only_the_selected_interval():
    # At x=0, Sigma=0 and Sigma'=-0.3. Two additional roots of negative
    # norm near the gap edges are outside the certified singleton interval.
    poles = np.array([-2.0, -1.0, 1.0, 2.0])
    residues = np.array([1.0, -0.1, -0.1, 1.0])
    pieces = [(poles, np.ones((1, 4)), residues[None])]
    _, report = ce_roots.effective(np.zeros(1), pieces, -1, 1)
    assert report["root_Ha"] == pytest.approx([0.0], abs=1e-12)
    assert report["quasiparticle_weight"] == pytest.approx([1 / 1.3], abs=1e-12)
    assert report["central_metric_lower_bound"] == pytest.approx(0.8, abs=1e-12)
    x = np.sqrt((6.8 - np.sqrt(6.8**2 - 4 * 5.2)) / 2)
    for other in [-x, x]:
        assert abs(other) < 1
        assert abs(other - np.sum(residues / (other - poles))) < 1e-12
        assert 1 + np.sum(residues / (other - poles) ** 2) < 0


@pytest.mark.parametrize(
    ("weight", "message"), [(-0.8, "nonpositive"), (-0.05, "exceeds unity")]
)
def test_reject_invalid_central_weight(weight, message):
    poles = np.array([-1.0, 1.0])
    legs = np.ones((1, 2))
    with pytest.raises(ArithmeticError, match=message):
        ce_roots.effective(np.zeros(1), [(poles, legs, weight * legs)], -1, 1)


def test_reject_invalid_gap_or_crossing():
    leg = np.array([[2.0]])
    pieces = [(np.array([-1.0]), leg, leg)]
    with pytest.raises(ValueError, match="ordered"):
        ce_roots.effective(np.array([0.2, -0.1]), pieces, -1, 1)
    with pytest.raises(ValueError, match="pole"):
        ce_roots.effective(np.zeros(1), pieces, -2, 1)
    with pytest.raises(ArithmeticError, match="crosses"):
        ce_roots.effective(np.zeros(1), pieces, -1, 0.5)
