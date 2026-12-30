"""Independent occupation, angular, phase and resolvent gates for Ce charge sectors."""

from dataclasses import replace
from math import comb, sqrt

import numpy as np
import pytest

from atomx.embedding.ed_dmft import _apply_cdag
from atomx.embedding.rare_earth_ct import (
    CeTransfer,
    charge_ladder,
    l_absorption,
    m_sticks,
    occupation,
)
from scripts import tier2_xas_ce as ce


def test_independent_channels_and_blocked_transition_sign():
    # For Uff=0, each ligand-f pair has a one-electron bonding orbital.
    model = CeTransfer(hybridization=0.31 + 0.61j, u_ff=0)
    v = model.hybridization
    expected_e, one = np.linalg.eigh([[0, v.conjugate()], [v, model.delta]])
    levels, vec = np.linalg.eigh(charge_ladder(model, "ground"))
    assert levels[0] == pytest.approx(14 * expected_e[0], abs=1e-12)
    assert occupation(model) == pytest.approx(14 * abs(one[1, 0]) ** 2, abs=1e-12)
    # Explicit interleaved Fock basis (ligand,f) for all 14 pairs.
    # Create f_4, accounting for the fermion sign from 5 occupied bits.
    source = np.zeros(14, complex)
    for mask in range(1 << 14):
        config = sum(1 << (2 * i + ((mask >> i) & 1)) for i in range(14))
        _, sign = _apply_cdag(config, 9)
        if sign:
            m = mask.bit_count()
            source[m] += sign * vec[m, 0] / sqrt(comb(14, m) * comb(13, m))
    _, final = np.linalg.eigh(charge_ladder(model, "M"))
    _, amp = m_sticks(model, 18)
    # M5 angular sum / 3 = (2j+1)*(3/5)/3 = 6/5.
    np.testing.assert_allclose(
        amp[0], -sqrt(6 / 5) * (final.conj().T @ source), atol=1e-10, rtol=0
    )


def test_m_pauli_closure_and_interference():
    model = CeTransfer()
    energies, amp = m_sticks(model, 18.5)
    norm = 1 - occupation(model) / 14
    np.testing.assert_allclose(
        np.sum(abs(amp) ** 2, axis=1), [1.2 * norm, 0.8 * norm], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(energies[1] - energies[0], 18.5, atol=1e-12)
    _, gi = np.linalg.eigh(charge_ladder(model, "ground"))
    _, gf = np.linalg.eigh(charge_ladder(model, "M"))
    incoherent = abs(gf.T) ** 2 @ (abs(gi[:-1, 0]) ** 2 * (1 - np.arange(14) / 14))
    assert np.max(abs(incoherent - abs(amp[0]) ** 2 / 1.2)) > 0.1


def test_5d_projected_propagator_against_full_discrete_band():
    model = CeTransfer(hybridization=0.4 - 0.61j)
    # Gauss integration of the flat 5d band using explicit orthogonal states.
    points, weights = np.polynomial.legendre.leggauss(32)
    local = np.sqrt(weights / 2)
    initial, vec = np.linalg.eigh(charge_ladder(model, "ground"))
    source = np.kron(vec[:, 0], local)
    h = np.kron(charge_ladder(model, "L"), np.eye(32))
    h += np.kron(np.eye(15), np.diag(points * model.d_width / 2))
    h += np.kron(
        np.diag(model.u_fd * np.arange(15) - model.u_dc), np.outer(local, local)
    )
    x = np.array([-12.0, -5.0, 0.0, 1.0, 5.0])
    ref = []
    for e in x:
        resolvent = np.linalg.solve(
            (e + initial[0] + 1.74j) * np.eye(len(h)) - h, source
        )
        ref.append(-np.vdot(source, resolvent).imag / np.pi)
    for edge, factor in [("L3", 8 / 9), ("L2", 4 / 9)]:
        actual = l_absorption(model, x, 3.48, edge)
        np.testing.assert_allclose(actual, np.array(ref) * factor, rtol=0, atol=1e-9)
    assert abs(np.vdot(source, source) - 1) < 1e-12


def test_hopping_phase_and_free_band_limits():
    base = CeTransfer()
    x = np.linspace(-20.0, 20.0, 321)
    rotated = replace(base, hybridization=base.hybridization * np.exp(1.3j))
    np.testing.assert_allclose(
        abs(m_sticks(base, 18)[1]), abs(m_sticks(rotated, 18)[1]), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        l_absorption(base, x, 3.48, "L3"),
        l_absorption(rotated, x, 3.48, "L3"),
        atol=1e-10,
        rtol=0,
    )
    free = replace(base, u_dc=0, u_fd=0, u_fc=0)
    expected = (
        8 / 9 * (np.arctan((x + 3) / 1.74) - np.arctan((x - 3) / 1.74)) / (6 * np.pi)
    )
    np.testing.assert_allclose(
        l_absorption(free, x, 3.48, "L3"), expected, atol=1e-11, rtol=0
    )


def test_ground_identity_and_invalid_input():
    with pytest.raises(ValueError, match="degenerate"):
        occupation(CeTransfer(delta=0, hybridization=0))
    with pytest.raises(ValueError):
        l_absorption(CeTransfer(), [1.0], 0, "L3")
    with pytest.raises(ValueError):
        l_absorption(CeTransfer(), [1.0], 3.48, "L1")
    with pytest.raises(ValueError):
        CeTransfer(u_ff=2j)


def test_single_offset_transfer_without_aps_realignment():
    model = CeTransfer()
    scans = {}
    for name, shift in [("L3", 18), ("L2", 18), ("APS", 21)]:
        edge = "L3" if name == "APS" else name
        y = l_absorption(model, ce.GRID, ce.SCANS[edge][2], edge)
        scans[name] = ce.GRID + shift, ce.frozen_score.gaussian(ce.GRID, y, 0.2), {}
    lines, _ = ce.white_lines(model, scans)
    assert lines["shift_eV"] == pytest.approx(18, abs=1e-8)
    for edge in ("L3", "L2"):
        assert lines[edge]["pearson_r"] == pytest.approx(1, abs=1e-10)
    assert not lines["APS"]["passed"]
    diagnostic = ce.relative_offset(lines)
    assert diagnostic["common_offset"]
    assert diagnostic["APS_minus_SPring8_eV"] == pytest.approx([3, 3], abs=0.021)
    assert ce.doublet(ce.GRID, np.exp(-(ce.GRID**2))) is None


def test_scan_background_and_frozen_identity(tmp_path):
    x = np.arange(-60, 81, dtype=float)
    mu = 1.2 - 0.02 * x + 3 * (x >= 0)
    energy = x + 5723
    _, y, meta = ce.preprocess(energy, mu, "L3", "", "")
    assert meta["jump"] == pytest.approx(3)
    np.testing.assert_allclose(y, (x >= 0) - (0.5 + np.arctan(2 * x / 3.48) / np.pi))
    with pytest.raises(ValueError, match="invalid scan"):
        ce.preprocess(energy[::-1], mu[::-1], "L3", "", "")
    with pytest.raises(ValueError, match="insufficient"):
        ce.preprocess(energy[31:], mu[31:], "L3", "", "")
    with pytest.raises(ValueError, match="invalid edge step"):
        ce.preprocess(energy, -mu, "L3", "", "")
    (tmp_path / "xaslib").mkdir()
    (tmp_path / "xaslib/Ce_271_CeO2.xdi").write_text("modified")
    with pytest.raises(ValueError, match="scan changed"):
        ce.read_edge(tmp_path / "nims_raw_data", "APS")
