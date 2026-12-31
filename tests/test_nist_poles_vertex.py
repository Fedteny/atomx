"""Covariant free loop, angular channels, reference poles and experiment."""

import copy
import json

import numpy as np
import pytest

from atomx.constants import ALPHA, HARTREE_EV
from atomx.properties.transitions import screened_vertex as free
from atomx.properties.transitions import vertex_green as green
from docs.nist_poles import vertex


@pytest.fixture(scope="module")
def saved():
    return json.loads(vertex.HERE.with_suffix(".json").read_text())


@pytest.mark.parametrize("seed", [0, 2, 7])
def test_noncollinear_singlet_trace(seed):
    # Independent, unreduced Feynman numerator in 4x4 Dirac algebra.
    t, v, q, e, a, b, c, d, x, y = np.random.default_rng(seed).normal(size=10)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    eye = np.eye(2)
    gam = np.array(
        [np.kron(pauli[2], eye)] + [np.kron(1j * pauli[1], s) for s in pauli]
    )
    sign = np.array([1.0, -1.0, -1.0, -1.0])
    p = np.array([e, t, 0, v])
    pp = np.array([e, t, 0, v + q])
    avg = x * (p + y * (pp - p))
    u = np.vstack([a * eye, b * (t * pauli[0] + v * pauli[2])])
    bar = np.vstack([c * eye, d * (t * pauli[0] + (v + q) * pauli[2])]).T @ gam[0]

    def propagator(mom):
        return np.eye(4) + np.einsum("i,ijk->jk", mom * sign, gam)

    num = sum(
        metric * g @ propagator(pp - avg) @ gam @ propagator(p - avg) @ g
        for g, metric in zip(gam, sign, strict=True)
    )
    z = bar @ (-num / 2 - gam) @ u
    expected = [np.trace(z[0]) / 2, 0.5j * np.trace(-z[1] @ pauli[1] + z[2] @ pauli[0])]
    actual = free._integrand(t, v, q, e, a, b, c, d, x, y)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("p", [0.03, 0.5, 1.5])
def test_ward_by_differencing_self_energy(p):
    e = np.sqrt(1 - (92 * ALPHA) ** 2)
    a, b = 0.9, -0.35
    density = a * a + p * p * b * b
    mass = a * a - p * p * b * b
    x, w = free._unit(120, True)

    def sigma(energy):
        # Mass counterterm constant in E. Integrate log(x) moments exactly.
        slash = energy * density - 2 * a * b * p * p
        logd = np.log(1 - (1 - x) * (energy * energy - p * p))
        return (
            4 * mass
            - 1.5 * slash
            + (
                -(4 * mass - 2 * (1 - x) * slash) * logd
                - 2 * mass
                + 2 * (1 - x) * slash
            )
            @ w
        )

    h = 1e-5
    derivative = (sigma(e + h) - sigma(e - h)) / (2 * h)
    _, _, v, m = free._matrix(0, p, 0, e, a, b, a, b, x, w, *free._unit(3))
    assert v + derivative == pytest.approx(0, abs=2e-9)
    assert m == pytest.approx(0, abs=1e-12)


def test_live_full_dirac_legs_and_reference_coefficients(saved):
    m = green.many_potential_1s2(92, points=800, order=6, lmax=1, upper=4)
    expected = saved["rows"][-1][0]["bound"]["windows"][3]
    np.testing.assert_allclose(
        m["windows"][-1]["partial_eV"], expected["partial_eV"][:2], atol=1e-8
    )
    np.testing.assert_allclose(m["singular"], m["expected_singular"], atol=1e-9)
    f = free.screened_vertex_1s2(92)
    assert f["norm"] == pytest.approx(1, abs=1e-9)
    np.testing.assert_allclose(f["tree_eV"], m["tree_cross_eV"], atol=1e-8)
    assert f["free_sum_eV"] == pytest.approx(
        saved["rows"][-1][0]["free"]["free_sum_eV"], abs=1e-10
    )


def test_all_archived_diagnostics(saved):
    assert vertex.sources() == saved["sources"]
    summary = vertex.analyze(saved["rows"])
    for z in vertex.CHARGES:
        s = summary[str(z)]
        assert abs(s["vr_eV"] - saved["summary"][str(z)]["vr_eV"]) < 1e-10
        assert abs(s["tree_error_eV"]) < 5e-5
        assert abs(s["joint_change_eV"]) < 0.003
        assert abs(s["frequency_change_eV"]) < 0.001
        assert abs(s["angular_change_eV"]) < 0.001
        if z in vertex.OLD:
            assert abs(s["single_error_eV"]) < 1e-5 * HARTREE_EV
            assert abs(s["double_error_eV"]) < 1e-5 * HARTREE_EV
        if z in vertex.RR:
            observed, unc, *_ = vertex.RR[z]
            assert s["inferred_irr_eV"] == pytest.approx(observed - s["incomplete_eV"])
            assert s["incomplete_pull"] == pytest.approx(-s["inferred_irr_eV"] / unc)


def test_reject_mismatched_states_and_invalid_basis(saved):
    rows = copy.deepcopy(saved["rows"])
    rows[0][0]["free"]["z"] = 90
    with pytest.raises(ValueError, match="wrong state"):
        vertex.analyze(rows)
    with pytest.raises(ValueError):
        free.screened_vertex_1s2(92.5)
    with pytest.raises(ValueError):
        green.many_potential_1s2(92, lmax=0)


@pytest.mark.xfail(
    strict=True, reason="Joint angular, Wick, radial increment exceeds 0.1 meV"
)
def test_sub_mev_stability(saved):
    assert max(abs(r["joint_change_eV"]) for r in saved["summary"].values()) < 1e-4


def test_rr_coverage_before_perturbed_orbital(saved):
    # The observed uncertainties admit even this intentionally incomplete
    # model. Distinguish coverage from validation of any individual graph.
    assert all(abs(saved["summary"][str(z)]["incomplete_pull"]) <= 1 for z in vertex.RR)


@pytest.mark.xfail(
    strict=True, reason="Table-assisted four-line U errors exceed experiment"
)
def test_heavy_experimental_gate(saved):
    lines = saved["summary"]["92"]["lines"]
    assert lines["within_1u"] == 4 and lines["mae_eV"] < 5.0325


@pytest.mark.parametrize("ell", [0, 1, 4, 15, 16, 32, 40])
def test_singlet_closure_and_yukawa_scaling(ell):
    from scipy.special import ive, kve

    couplings = green._couplings(ell, 92 * ALPHA)
    trace = sum(np.trace(block) for _, _, block, _ in couplings)
    assert trace == pytest.approx(-2 * (2 * ell + 1), abs=3e-10)
    # Include a point where the unscaled functions overflow separately.
    r = np.geomspace(1e-12, 1e3, 750)
    left, right, diagonal = green._yukawa(ell, 1.0, r)
    for values in left, right, diagonal:
        assert np.all(np.isfinite(values))
    assert diagonal[0] * r[0] == pytest.approx(1 / (2 * ell + 1), rel=1e-10)
    test = r > 1e-3
    t = r[test]
    i = ive(ell + 0.5, t) / np.sqrt(t)
    k = kve(ell + 0.5, t) / np.sqrt(t)
    np.testing.assert_allclose(diagonal[test], i * k, rtol=2e-11)
    np.testing.assert_allclose(
        left[test][1:], i[:-1] / i[1:] * np.exp(-np.diff(t)), rtol=2e-11
    )
    np.testing.assert_allclose(
        right[test][:-1], k[1:] / k[:-1] * np.exp(-np.diff(t)), rtol=2e-11
    )


def test_extended_uranium_joint_and_separate_limits(saved):
    summary = vertex.high_limits(saved["high"])
    assert abs(summary["vr_eV"] - saved["high_summary"]["vr_eV"]) < 1e-10
    for field in ("joint", "angular", "frequency", "quadrature"):
        assert abs(summary[field + "_change_eV"]) < 1e-4


@pytest.mark.parametrize("kappa,frequency", [(-1, 0.1), (3, 0.4), (12, 32), (-41, 128)])
def test_scaled_complex_wronskian(kappa, frequency):
    # det(T)=1 for the local Dirac transport. Removing the numerical
    # normalizations must restore the same two-solution Wronskian.
    zeta = 92 * ALPHA
    omega = frequency * zeta
    (r, *_), _ = green._radial(zeta, 1850, omega)
    energy = np.sqrt(1 - zeta * zeta) + 1j * omega
    _, _, left, right, w = green._pair(kappa, zeta, energy, r)
    assert np.min(abs(w)) > 1e-3
    np.testing.assert_allclose(
        w[1:] * right[:-1], w[:-1] * left[1:], rtol=1e-12, atol=1e-13
    )
