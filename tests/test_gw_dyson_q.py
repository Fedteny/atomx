"""Independent real-space and pole checks for the periodic GW response."""

from dataclasses import replace

import numpy as np
import pytest

from atomx.embedding.band_bse import screen_w
from atomx.methods.finite_q import (
    BlochBlock,
    FiniteQScreening,
    SignedPoles,
    build_screening,
)
from docs.gw_dyson import q as evidence

B = np.array([[1.1, 0.2, -0.1], [0.1, 1.3, 0.2], [0.0, 0.1, 1.2]])
K = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 0]]) / 3
Q = np.array([1, 0, 0]) / 3
G = np.array([[1, 0, 0], [0, 0, 0], [-1, 0, 0]])
Z = np.array([0, 0.2 + 0.03j, 0.8 + 0.07j, 2j])


def _unitary(rng, n, m):
    shape = (n, m)
    return np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))[0].T


def _blocks(nspin=2):
    rng = np.random.default_rng(5631)
    blocks = []
    for i, k in enumerate(K):
        g = np.arange(-2, 3)[:, None] * np.array([1, 0, 0])
        c = _unitary(rng, 5 * nspin, 4).reshape(4, nspin, 5)
        e = np.repeat([-0.2 - 0.03 * i, 0.5 + 0.07 * i], 2)
        blocks.append(BlochBlock(k, e, g, c))
    return blocks


def _model(blocks, *, q=Q, g=G, spin=1):
    return build_screening(
        mesh=[3, 1, 1],
        k_fractional=[b.k_fractional for b in blocks],
        reciprocal=B,
        q_fractional=q,
        fields=g,
        nocc=2,
        spin_multiplicity=spin,
        load=blocks.__getitem__,
    )


def _real_space_chi(blocks):
    # 17 nodes exceed all possible interband plane-wave differences plus G.
    x = np.arange(17) / 17
    shift = np.exp(2j * np.pi * (G + Q)[:, :1] * x)
    states = [
        b.coefficients @ np.exp(2j * np.pi * (b.miller + b.k_fractional)[:, :1] * x)
        for b in blocks
    ]
    chi = np.zeros((len(Z), 3, 3), complex)
    for i, a in enumerate(blocks):
        j = (i + 1) % 3
        for n, ei in enumerate(a.energy_ha):
            for m, ej in enumerate(blocks[j].energy_ha):
                df = int(n < 2) - int(m < 2)
                if not df:
                    continue
                cross = (states[j][m].conj() * states[i][n]).sum(axis=0)
                r = shift @ cross / len(x)
                chi += (df / (Z + ei - ej))[:, None, None] * np.outer(r.conj(), r)
    return chi * abs(np.linalg.det(B)) / (2 * np.pi) ** 3 / len(blocks)


@pytest.mark.parametrize("components", [1, 2, 4])
def test_spinor_density_full_lindhard_and_w_modes(components):
    blocks = _blocks(components)
    model = _model(blocks)
    response = model.solve(Z)
    chi = _real_space_chi(blocks)
    w = np.stack([screen_w(c, model.v) for c in chi])
    np.testing.assert_allclose(response.w, w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(response.loss, -w[:, 1, 1].imag / model.v[1], atol=1e-13)
    assert response.max_solve_residual < 1e-12
    assert np.max(abs(response.w[:, 0, 1].imag)) > 1e-5
    assert np.max(abs(response.loss + (1 / response.epsilon[:, 1, 1]).imag)) > 1e-7

    modes = model.correlation_modes()
    np.testing.assert_allclose(modes.evaluate(Z), w - np.diag(model.v), atol=1e-11)
    m0, m1 = model.polarization.moments()
    outer = np.sqrt(np.outer(model.v, model.v))
    np.testing.assert_allclose(
        modes.moments(), [outer * m0, outer * (m1 + m0 @ m0)], atol=1e-12
    )
    assert (
        np.max(abs(m0)) > 1e-6
    )  # A projected nonreciprocal case is not an even function of z.
    with pytest.raises(ValueError, match="budget"):
        model.correlation_modes(max_transitions=3)
    neg = _model(blocks, q=-Q, g=-G)
    np.testing.assert_allclose(neg.solve(-Z.conj()).w, response.w.conj(), atol=1e-12)


def test_degenerate_gauge_spin_rotation_and_reciprocal_relabelling():
    blocks = _blocks()
    reference = _model(blocks).solve(Z)
    rng = np.random.default_rng(2781)
    u = _unitary(rng, 2, 2)
    rotated = []
    for i, b in enumerate(blocks):
        shift = np.array([i - 1, 1, 0])
        c = np.einsum("ab,nbg->nag", u, b.coefficients)
        for pair in [slice(0, 2), slice(2, 4)]:
            c[pair] = np.einsum("ij,jsg->isg", _unitary(rng, 2, 2), c[pair])
        rotated.append(
            replace(
                b,
                k_fractional=b.k_fractional + shift,
                miller=b.miller - shift,
                coefficients=c,
            )
        )
    perm = [2, 0, 1]
    model = _model(rotated[::-1], g=G[perm])
    np.testing.assert_allclose(
        model.solve(Z).w, reference.w[:, perm][:, :, perm], atol=1e-12
    )
    np.testing.assert_allclose(model.solve(Z).loss, reference.loss, atol=1e-12)


def test_scalar_doublet_matches_explicit_spin():
    blocks = _blocks(1)
    reference = _model(blocks, spin=2).solve(Z)
    spin = []
    for b in blocks:
        c = np.zeros((4, 2, 5), complex)
        c[0, 0, :], c[1, 1, :] = b.coefficients[0, 0], b.coefficients[0, 0]
        c[2, 0, :], c[3, 1, :] = b.coefficients[2, 0], b.coefficients[2, 0]
        spin.append(replace(b, coefficients=c))
    # Select just one occupied and one empty scalar band for this doublet.
    scalar = [
        replace(b, energy_ha=b.energy_ha[[0, 2]], coefficients=b.coefficients[[0, 2]])
        for b in blocks
    ]
    one = build_screening(
        mesh=[3, 1, 1],
        k_fractional=K,
        reciprocal=B,
        q_fractional=Q,
        fields=G,
        nocc=1,
        spin_multiplicity=2,
        load=scalar.__getitem__,
    )
    np.testing.assert_allclose(one.solve(Z).w, _model(spin).solve(Z).w, atol=1e-12)
    assert np.max(abs(one.solve(Z).w - reference.w)) > 1e-4


def test_analytic_boson_pole_loss_and_first_moment():
    d, a = 0.8, 0.25
    model = FiniteQScreening(
        Q, B, [[0, 0, 0]], SignedPoles([d, -d], np.sqrt([[a], [a]]))
    )
    wd = np.sqrt(d**2 + 2 * d * a)
    modes = model.correlation_modes()
    np.testing.assert_allclose(modes.energy_ha, [-wd, wd], atol=1e-14)
    z = np.r_[Z, wd + 1e-4j]
    response = model.solve(z)
    exact = 1 + 2 * d * a / (z**2 - wd**2)
    np.testing.assert_allclose(
        response.w[:, 0, 0] / model.v[0], exact, rtol=1e-11, atol=1e-12
    )
    assert np.min(response.loss) >= 0
    # Positive pole alone saturates 2/pi int_0^inf w [-Im eps^-1] dw.
    np.testing.assert_allclose(
        2 * wd * abs(modes.rows[1, 0]) ** 2 / model.v[0], 2 * d * a, rtol=1e-13
    )


def test_reject_metal_spin_double_counting_and_invalid_geometry():
    blocks = _blocks()
    with pytest.raises(ValueError, match="spin"):
        _model(blocks, spin=2)
    with pytest.raises(ValueError, match="commensurate"):
        _model(blocks, q=Q / 2)
    for q, g in [(Q * 0, G), (Q, G[:1]), (Q, np.vstack([G, G[1]]))]:
        with pytest.raises(ValueError, match="unique fields"):
            _model(blocks, q=q, g=g)
    with pytest.raises(ValueError, match="upper half plane"):
        _model(blocks).solve([0.2 - 0.3j])
    with pytest.raises(ValueError, match="orthonormal"):
        _model(
            [replace(blocks[0], coefficients=blocks[0].coefficients * 2), *blocks[1:]]
        )
    with pytest.raises(ValueError, match="insulating"):
        _model(
            [
                replace(blocks[0], energy_ha=np.array([-0.8, -0.8, -0.4, -0.4])),
                *blocks[1:],
            ]
        )


def test_optical_archive_head_and_independent_window():
    result = evidence.optical_limit()
    assert result["samples"] == 46
    assert max(item["signed_pair_residual"] for item in result["mesh"].values()) < 1e-9
    assert result["observed_peak_eV"] == pytest.approx(4.20, abs=0.001)


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Si optical MAE still exceeds exciting"
)
def test_optical_gate():
    assert evidence.optical_limit()["beats_exciting"]


def test_si_q_curves_window_and_head_replay():
    curves = evidence.finite_q()
    assert len(curves) == 8
    assert curves["7_100"]["replay"]["max_loss_deviation"] < 1e-10
    for tag, row in curves.items():
        assert row["fields"] == 18
        assert row["equal_time_max_ha"] < 1e-9
        assert 0 < row["f_window_over_model"] <= 1
        assert 0 < row["f_sum_relative_to_local"] < 1
        if tag.endswith("_s"):
            assert 18.0 < row["eels_fitted_maximum_eV"] < 18.3
    # Retain the sign of both the gain and the degradation due to local fields.
    for direction, sign in [("100", -1), ("111", 1)]:
        row = curves[f"14_{direction}"]
        assert np.sign(row["peak_eV"] - row["head_only_peak_eV"]) == sign
