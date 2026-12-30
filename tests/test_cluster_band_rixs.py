"""Internal gates for cluster_band_rixs (R5 spectator-multiplet RIXS).

Toy cluster: two d orbitals (a, b) x spin, built by exact Fock algebra in
the full 16-dim Fock space (projected to particle sectors), so every
Hamiltonian is operator-derived (no hand-derived signs). Gates:

1. Closure: sum_mu |<mu|d_q|g>|^2 == <g|n_q|g> for every spin-orbital q.
2. Sum rule: int d(w_loss) I == sum_k |p1_k|^2 <g|D2^+ D2|g>, any w_in.
3. Multiplet-free (U=U'=J=t_c=delta=0): loss weight only on the eps_a
   doublet, line at eps_a - e_g + eps_k (band RIXS reduction).
4. Core-hole mixing (t_c, delta_a): module == direct resolvent reference.
"""

from __future__ import annotations

import numpy as np
import pytest

from atomx.embedding.cluster_band_rixs import (
    SpectatorInputs,
    loss_spectrum,
    overlap_and_dipoles,
    spectator_amplitudes,
)

NQ = 4  # (a↑, a↓, b↑, b↓) = (0, 1, 2, 3)
FDIM = 1 << NQ


def _full_fock():
    cdag = np.zeros((NQ, FDIM, FDIM))
    c = np.zeros((NQ, FDIM, FDIM))
    occ = np.zeros((NQ, FDIM, FDIM))
    for mask in range(FDIM):
        occ[:, mask, mask] = [(mask >> q) & 1 for q in range(NQ)]
        for q in range(NQ):
            if (mask >> q) & 1:
                m2 = mask & ~(1 << q)
                sign = (-1) ** (bin(mask & ((1 << q) - 1)).count("1"))
                c[q, m2, mask] = sign
                cdag[q, mask, m2] = sign
    return cdag, c, occ


CDAG, C, OCC = _full_fock()


def _sector(n):
    cols = [m for m in range(FDIM) if bin(m).count("1") == n]
    p = np.zeros((FDIM, len(cols)))
    for j, m in enumerate(cols):
        p[m, j] = 1.0
    return p


P2 = _sector(2)
P1 = _sector(1)


def _n2(op):
    return P2.T @ op @ P2


def _h_d(eps_a, eps_b, u, up, j_hund):
    """Two-orbital Hubbard+Hund, projected to n=2 (operator-derived)."""
    h = eps_a * _n2(OCC[0] + OCC[1]) + eps_b * _n2(OCC[2] + OCC[3])
    for uq, dq in ((0, 1), (2, 3)):
        h = h + u * _n2(OCC[uq] @ OCC[dq])
    for s_i, s_j in ((0, 2), (1, 3)):  # same-spin inter-orbital: U' - J
        h = h + (up - j_hund) * _n2(OCC[s_i] @ OCC[s_j])
    for a_i, b_j in ((0, 3), (1, 2), (2, 1), (3, 0)):  # opposite-spin U'
        h = h + up * _n2(OCC[a_i] @ OCC[b_j])
    return h


def _h_t(t):
    h = np.zeros((FDIM, FDIM))
    for s in range(2):
        h = h + t * (CDAG[s] @ C[2 + s] + CDAG[2 + s] @ C[s])
    return _n2(h)


def _dip2_rows(p2):
    """<mu|D2|n=2> = sum_q p2_q <n=1; mu| d_q | n=2>, exact via P1^T c_q P2."""
    rows = np.zeros((4, 6), dtype=complex)
    for q in range(NQ):
        block = P1.T @ C[q] @ P2
        rows += p2[q] * block
    return rows


def _inputs(u=3.0, up=2.5, j=1.0, t_c=0.4, delta_a=0.3, p2=None):
    eps_a, eps_b = 0.0, 0.5
    h_d = _h_d(eps_a, eps_b, u, up, j)
    e_vals, e_vecs = np.linalg.eigh(h_d)
    e_g, g = e_vals[0], e_vecs[:, 0]
    h_c = h_d + (-delta_a) * _n2(OCC[0] + OCC[1]) + _h_t(t_c)
    p2 = np.ones(NQ) if p2 is None else p2
    evals_c, overlap_g, dip2_fm, evecs_c = overlap_and_dipoles(
        h_c, g, _dip2_rows(p2))
    evals_f = np.array([eps_a, eps_a, eps_b, eps_b])
    return SpectatorInputs(evals_c, evecs_c, overlap_g, dip2_fm, evals_f, e_g), e_g, g, h_c


def test_closure_gate():
    """sum_mu |<mu|d_q|g>|^2 == <g|n_q|g> for every spin-orbital q."""
    _, _, g, _ = _inputs()
    for q in range(NQ):
        proj = P1.T @ C[q] @ P2 @ g          # (4,) over n=1 states
        lhs = float(np.sum(np.abs(proj) ** 2))
        rhs = float(np.real(g.conj() @ _n2(OCC[q]) @ g))
        assert lhs == pytest.approx(rhs, abs=1e-12)


def test_sum_rule_gate():
    """int d(w_loss) I == sum_k |p1_k|^2 ||D2 G_k g||^2, exact at any w_in.

    The KH resolvent G_k = [(w_in - eps_k) I - H_c + i*Gamma]^-1 stays on
    the left of D2^+ D2 (no cross-nu collapse is assumed or needed).
    """
    inp, _, g, h_c = _inputs()
    rng = np.random.default_rng(7)
    eps_k = np.array([-0.3, 0.1, 0.45])
    p1_k = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    d2 = _dip2_rows(np.ones(NQ))
    grid = np.linspace(-15.0, 15.0, 400001)
    for w_in in (2.0, 3.7, 8.2):
        amps = spectator_amplitudes(inp, w_in, eps_k, p1_k, gamma=0.2)
        spec = loss_spectrum(amps, inp, eps_k, grid, eta_loss=0.3)
        lhs = float(np.trapezoid(spec, grid))
        # analytic in-grid mass of each normalized Lorentzian line
        w_lines = (inp.evals_f[None, :] - inp.e_g) + eps_k[:, None]
        frac = (np.arctan((grid[-1] - w_lines) / 0.3)
                - np.arctan((grid[0] - w_lines) / 0.3)) / np.pi
        rhs_grid = float(np.sum(np.abs(amps) ** 2 * frac))
        assert lhs == pytest.approx(rhs_grid, rel=1e-4)
        # full sum rule including the (here negligible) far tails
        rhs = 0.0
        for ik in range(3):
            res = np.linalg.solve(
                (w_in - eps_k[ik]) * np.eye(6) - h_c + 0.2j * np.eye(6), g)
            rhs += abs(p1_k[ik]) ** 2 * float(np.real(res.conj() @ (d2.conj().T @ (d2 @ res))))
        assert lhs == pytest.approx(rhs, rel=2e-2)


def test_multiplet_free_band_reduction():
    """U=U'=J=t_c=delta=0: loss weight only on the eps_a doublet."""
    eps_a, eps_b = -0.5, 0.5
    h_d = _h_d(eps_a, eps_b, 0.0, 0.0, 0.0)
    e_vals, e_vecs = np.linalg.eigh(h_d)
    e_g, g = e_vals[0], e_vecs[:, 0]
    assert e_g == pytest.approx(2 * eps_a, abs=1e-12)
    h_c = h_d.copy()
    evals_c, overlap_g, dip2_fm, _ = overlap_and_dipoles(
        h_c, g, _dip2_rows(np.ones(NQ)))
    evals_f = np.array([eps_a, eps_a, eps_b, eps_b])
    inp = SpectatorInputs(evals_c, np.eye(6), overlap_g, dip2_fm, evals_f, e_g)
    eps_k = np.array([-0.2, 0.3])
    p1_k = np.array([1.0, 1.0])
    amps = spectator_amplitudes(inp, 2.0, eps_k, p1_k, gamma=0.1)
    for ik in range(2):
        w = np.abs(amps[ik]) ** 2
        assert w[2] == pytest.approx(0.0, abs=1e-12)
        assert w[3] == pytest.approx(0.0, abs=1e-12)
        assert w[0] + w[1] > 0
        grid = np.linspace(-5, 5, 200001)
        spec = loss_spectrum(amps[ik:ik + 1], inp, eps_k[ik:ik + 1], grid, 0.02)
        peak = grid[int(np.argmax(spec))]
        assert peak == pytest.approx(eps_a - e_g + eps_k[ik], abs=1e-3)


def test_corehole_mixing_reference():
    """Core-hole mixing (t_c, delta_a): module == direct resolvent reference."""
    inp, _, g, h_c = _inputs()
    eps_k = np.array([0.15])
    p1_k = np.array([1.0])
    w_in, gamma = 3.2, 0.15
    amps = spectator_amplitudes(inp, w_in, eps_k, p1_k, gamma)
    d2 = _dip2_rows(np.ones(NQ))
    res = np.linalg.solve(
        (w_in - eps_k[0]) * np.eye(6) - h_c + 1j * gamma * np.eye(6), g)
    ref = d2 @ res
    assert np.max(np.abs(amps[0] - ref)) < 1e-12
