"""Production gates for the ct_spectator_inputs adapter (R5 wiring).

Real charge_transfer_multiplet machinery feeds the spectator-multiplet RIXS
core. Gates:

A. Multiplet line positions: loss lines sit at evals_f(d^{n-1}) - E_g + eps_k,
   with evals_f equal to an independently eigh'd d^{n-1} block.
B. Resolvent sum rule with adapter inputs (any omega_in).
C. Independent KH reference: explicit resolvent solve in the st_c basis +
   explicit T^+ application matches spectator_amplitudes.
"""

from __future__ import annotations

import numpy as np
import pytest

from atomx.embedding.charge_transfer_multiplet import (
    BlockParameters,
    apply_dipole_dagger,
    build_block,
    cubic_crystal_field,
    ras_states,
)
from atomx.embedding.cluster_band_rixs import (
    ct_spectator_inputs,
    loss_spectrum,
    spectator_amplitudes,
)


def _pars(ten_dq=1.0, f2=0.0, f4=0.0, with_corehole=False):
    h_d = cubic_crystal_field(ten_dq)
    pd = {"F0pd": 2.0, "F2pd": 1.0, "G1pd": 0.5, "G3pd": 0.3} if with_corehole else None
    return BlockParameters(
        h_d=h_d, F0dd=0.0, F2dd=f2, F4dd=f4, zeta_d=0.0,
        pd=pd, eps_p=-100.0 if with_corehole else 0.0,
        zeta_p=5.0 if with_corehole else 0.0,
    )


def _d_block_evals(n_d, par):
    st = ras_states(n_d, 6, 0, False)
    return np.linalg.eigvalsh(build_block(st, par).toarray())


def test_line_positions_d1_to_d0():
    """d^1 ground (t2g/e_g split) -> d^0 single line at -E_g + eps_k."""
    ini = _pars(ten_dq=1.0)
    inp, sec = ct_spectator_inputs(1, ini, _pars(with_corehole=True))
    e_g = sec["e_g"]
    # independent d^1 ground check: lowest eigenvalue = -0.4 * 10Dq
    assert e_g == pytest.approx(-0.4, abs=1e-10)
    # final d^0: one state at zero (mod q tiling)
    nf = len(sec["st_f"])
    assert nf == 1
    assert np.allclose(inp.evals_f, 0.0, atol=1e-12)
    eps_k = np.array([-0.15, 0.25])
    p1_k = np.array([1.0, 0.5])
    w_in, gamma = -85.0, 2.0  # above the 2p threshold
    amps = spectator_amplitudes(inp, w_in, eps_k, p1_k, gamma)
    grid = np.linspace(0.0, 1.5, 300001)
    spec = loss_spectrum(amps, inp, eps_k, grid, eta_loss=0.02)
    for eps in eps_k:
        w_line = 0.0 - e_g + eps
        i0 = int(np.argmin(np.abs(grid - w_line)))
        assert spec[i0] == pytest.approx(
            np.max(spec[np.abs(grid - w_line) < 0.05]), rel=1e-6)


def test_line_positions_d2_multiplet():
    """d^2 ground -> d^1 final: adapter evals_f == independent d^1 block."""
    ini = _pars(ten_dq=0.8, f2=0.6, f4=0.4)
    inp, sec = ct_spectator_inputs(2, ini, _pars(ten_dq=0.8, with_corehole=True))
    ref = _d_block_evals(1, ini)
    nf = len(sec["st_f"])
    assert np.allclose(np.sort(inp.evals_f[:nf]), np.sort(ref), atol=1e-10)
    eps_k = np.array([0.0])
    p1_k = np.array([1.0])
    amps = spectator_amplitudes(inp, -85.0, eps_k, p1_k, 2.0)
    grid = np.linspace(0.0, 4.0, 800001)
    spec = loss_spectrum(amps, inp, eps_k, grid, eta_loss=0.01)
    # every d^1 multiplet line must appear within a narrow window
    e_g = sec["e_g"]
    for ef in ref:
        wl = ef - e_g
        if wl < 0.05 or wl > 3.95:
            continue
        win = np.abs(grid - wl) < 0.03
        assert np.max(spec[win]) > 0.0, f"multiplet line at {wl:.4f} missing"


def test_resolvent_sum_rule_adapter():
    """int I == sum_k |p1_k|^2 ||dip2_fm @ (overlap/denom_k)||^2 (analytic grid)."""
    ini = _pars(ten_dq=1.0)
    inp, sec = ct_spectator_inputs(1, ini, _pars(with_corehole=True))
    rng = np.random.default_rng(11)
    eps_k = np.array([-0.2, 0.1, 0.4])
    p1_k = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    grid = np.linspace(-30.0, 30.0, 600001)
    for w_in in (-80.0, -75.3, -60.0):
        amps = spectator_amplitudes(inp, w_in, eps_k, p1_k, gamma=2.0)
        spec = loss_spectrum(amps, inp, eps_k, grid, eta_loss=0.5)
        lhs = float(np.trapezoid(spec, grid))
        denom = w_in - eps_k[:, None] - inp.evals_c[None, :] + 2.0j
        w_knu = inp.overlap_g[None, :] / denom
        ref = w_knu @ inp.dip2_fm.T
        rhs = float(np.sum(np.abs(p1_k[:, None] * ref) ** 2))
        w_lines = (inp.evals_f[None, :] - inp.e_g) + eps_k[:, None]
        frac = (np.arctan((grid[-1] - w_lines) / 0.5)
                - np.arctan((grid[0] - w_lines) / 0.5)) / np.pi
        rhs_grid = float(np.sum(np.abs(p1_k[:, None] * ref) ** 2 * frac))
        assert lhs == pytest.approx(rhs_grid, rel=1e-4)
        assert lhs == pytest.approx(rhs, rel=2e-2)


def test_independent_kh_reference():
    """Explicit resolvent solve + explicit T^+ == spectator_amplitudes."""
    ini = _pars(ten_dq=1.0)
    inp, sec = ct_spectator_inputs(1, ini, _pars(with_corehole=True))
    st_c, st_f = sec["st_c"], sec["st_f"]
    g, h_c = sec["g"], sec["h_c"]
    lo_mask = (1 << 20) - 1
    hi_mask = (-1) << 26
    g_idx = {}
    for j, s in enumerate(sec["st_g"]):
        g_idx[(s & lo_mask) | (s & hi_mask)] = j
    match = np.array([g_idx[(s & lo_mask) | (s & hi_mask)] for s in st_c])
    g_mapped = g[match]
    eps_k = np.array([0.33])
    p1_k = np.array([0.7 + 0.2j])
    w_in, gamma = -70.0, 1.5
    amps = spectator_amplitudes(inp, w_in, eps_k, p1_k, gamma)
    res = np.linalg.solve(
        (w_in - eps_k[0]) * np.eye(len(st_c)) - h_c + 1j * gamma * np.eye(len(st_c)),
        g_mapped)
    evecs_f = sec["evecs_f"]
    for q in (-1, 0, 1):
        out = apply_dipole_dagger(res, st_c, st_f, q)
        amp_ref = evecs_f.conj().T @ out
        block = slice((q + 1) * len(st_f), (q + 2) * len(st_f))
        assert np.max(np.abs(amps[0, block] - p1_k[0] * amp_ref)) < 1e-10
