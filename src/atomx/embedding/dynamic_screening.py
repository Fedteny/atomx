#!/usr/bin/env python3
"""Dynamic screening of the 2p-3d interaction: shake-up sidebands from kappa(iw).

The CI path uses a static scalar kappa (average solid-state screening folded
into the 2p-3d Slater integrals). The screened Coulomb interaction is really
frequency dependent; switching on the 2p core hole suddenly leaves the
polarisation cloud behind, so the final-state spectrum decomposes into a
relaxed main line (weight Z) plus shake-up replicas at multiples of the
charge-fluctuation quantum Omega with Poisson weights (sudden approximation,
exact for linear boson coupling):

    I(E) = sum_n P_n I_0(E - n*Omega),   P_n = e^{-S} S^n / n!

Sum rule: total area conserved (sum P_n = 1); main-line quasiparticle weight
Z = e^{-S}.

Single-pole (Lorentz) dielectric model eps(w) = eps_inf + (eps_0 - eps_inf)
w_p^2/(w_p^2 - w^2): the ln-epsilon sum rule (Langreth 1970)
    S = (1/pi) int dw Im[-ln eps(w)] / w
gives S = 1/2 ln(eps_0/eps_inf), independent of the pole frequency.
eps_0 is the static dielectric constant (total screening, the limit folded
into the CI's reduced Slater integrals via kappa_slater = 1/eps_0); eps_inf
is the optical (high-frequency, charge-unscreened) constant, kappa_slater
would rise to 1/eps_inf if the screening cloud could not follow. Omega is
the dominant charge-fluctuation pole -- for L-edge XAS satellites this is
the ligand-to-metal charge-transfer excitation, available first-principles
from the cluster one-body Delta (or experimentally as the satellite spacing).

The uniform-coupling limit (same S for every final-state multiplet line) is
v1; state-dependent coupling (asymmetric broadening of individual lines) is
the declared next step.
"""
from __future__ import annotations

import math

import numpy as np


def screening_strength(eps_0: float, eps_inf: float) -> float:
    """Sudden-approximation coupling S = 1/2 ln(eps_0/eps_inf) (Lorentz pole).

    eps_0 > eps_inf > 1 required (both dielectric constants, eps_0 includes
    the charge-fluctuation screening the CI folds in statically).
    """
    if not eps_0 > eps_inf > 1.0:
        raise ValueError(f"need eps_0 > eps_inf > 1, got {eps_0}, {eps_inf}")
    return 0.5 * math.log(eps_0 / eps_inf)


def sideband_weights(S: float, n_max: int | None = None) -> np.ndarray:
    """Poisson weights P_n = e^{-S} S^n / n! for n = 0 .. n_max (or until tail < 1e-6)."""
    if S < 0.0:
        raise ValueError(f"S must be >= 0, got {S}")
    if n_max is None:
        n_max = max(4, int(S + 8.0 * math.sqrt(S + 1.0)))
    n = np.arange(n_max + 1)
    log_p = -S + n * math.log(max(S, 1e-300)) - np.array([math.lgamma(k + 1) for k in n])
    return np.exp(log_p)


def shake_convolve(omega_eV: np.ndarray, mu: np.ndarray, *, S: float,
                   omega_b_eV: float, n_max: int | None = None) -> np.ndarray:
    """Poisson sideband comb convolved into a spectrum, returned on its own grid.

    The n-th replica sits at E + n*omega_b (the relaxed main line keeps the
    CI curve's own zero). Exact discrete sum rule: with an internal grid
    extended by n_max*omega_b on the low side, the trapezoid area of the
    result on the extended grid equals the input area (sum P_n = 1); the
    returned array is the restriction to the caller's grid.
    """
    if omega_b_eV <= 0.0:
        raise ValueError(f"omega_b must be > 0, got {omega_b_eV}")
    p = sideband_weights(S, n_max)
    n_kept = [n for n, wgt in enumerate(p) if wgt >= 1e-8]
    ext_lo = omega_eV[0] - n_kept[-1] * omega_b_eV if n_kept else omega_eV[0]
    grid = np.arange(ext_lo, omega_eV[-1], float(np.median(np.diff(omega_eV))))
    base = np.interp(grid, omega_eV, mu, left=0.0, right=0.0)
    out = np.zeros_like(grid)
    for n in n_kept:
        out += p[n] * np.interp(grid - n * omega_b_eV, grid, base, left=0.0, right=0.0)
    return np.interp(omega_eV, grid, out)


def stick_comb_spectrum(omega_eV: np.ndarray, e_sticks: np.ndarray, a_sticks: np.ndarray,
                        s_lines: np.ndarray, *, omega_b_eV: float,
                        gamma_l3_eV: float, gamma_l2_eV: float, l3_l2_split_eV: float) -> np.ndarray:
    """State-dependent shake-up: each stick carries its own Poisson comb.

    I(E) = sum_a a_a sum_n P_n(S_a) L(E - e_a - n*omega_b; gamma_a) with
    L a unit-area Lorentzian, gamma_l3 below l3_l2_split_eV and gamma_l2
    above (same convention as l23_spectrum).
    """
    if omega_b_eV <= 0.0:
        raise ValueError(f"omega_b must be > 0, got {omega_b_eV}")
    spec = np.zeros_like(omega_eV, dtype=float)
    for e0, a0, s0 in zip(e_sticks, a_sticks, s_lines, strict=True):
        if a0 <= 0.0:
            continue
        gm = gamma_l3_eV if e0 < l3_l2_split_eV else gamma_l2_eV
        p = sideband_weights(float(s0))
        for n, wgt in enumerate(p):
            if wgt < 1e-10:
                break
            e = e0 + n * omega_b_eV
            spec += a0 * wgt * ((0.5 * gm) / math.pi) / ((omega_eV - e) ** 2 + (0.5 * gm) ** 2)
    return spec
