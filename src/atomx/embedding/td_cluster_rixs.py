"""Time-resolved RIXS of a pumped correlated cluster: finite pulses (SFC2).

System: a cluster driven by a classical pump of arbitrary envelope (Peierls
phase phi(t) on the bonds) and probed by a weak x-ray pulse of envelope
e(t) centred at delay tau; the emitted photon is frequency-resolved.

Second-order amplitude for final state |f> (at time T after the pump) and
emitted frequency w_out (hbar = 1, x-ray carrier removed so that w_in is
measured from the same zero as the cluster energies):

    chi'(t) = -i (H_I(t) - i Gamma/2) chi(t) + D_in psi_g(t) e(t) e^{-i w_in t}
    A_f(w_out) = int dt e^{i w_out t} <f| U_F(T, t) D_out^+ chi(t)>,

psi_g(t) the pumped ground state, U_F the pumped final-manifold propagator
(the final basis <f| is propagated backwards from T). Spectrum
S_f(w_out) = |A_f|^2. All three propagations use the exponential midpoint
rule (second order in dt; Richardson extrapolation in the gates).

Static limit (exact identity, gate T1):
    A_f = e^{-i E_f T} i KH_f(w') e~(w' - w_in),  w' = w_out + E_f - E_g,
    KH_f(w) = <f|D_out^+ (w + E_g - H_I + i Gamma/2)^{-1} D_in|g>,
    e~(mu) = int e(t) e^{i mu t} dt.
Long flat-top pump: the emission into a pump-blind final state peaks at
the Floquet quasi-energy loss (-eps_g) of embedding.floquet_cluster (T2).

Assumptions: classical pump, weak probe (second order), constant core-hole
width, no dissipation of the valence manifold.
Oracle: tests/test_td_cluster_rixs.py; Floquet cross-anchor in
scripts/rixs_sfc2_trrixs.py.
Units: eV, time in 1/eV (1 eV^-1 = 0.6582 fs).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

__all__ = ["peierls_hamiltonian", "propagate", "trrixs_amplitudes", "trrixs_amplitudes_batch",
           "gaussian_probe", "gaussian_probe_ft", "flat_top_envelope"]


def peierls_hamiltonian(H0, K, t_hop, phi):
    """H(t) = H0 - t_hop (e^{i phi} K + e^{-i phi} K^+)."""
    return H0 - t_hop * (np.exp(1j * phi) * K + np.exp(-1j * phi) * K.conj().T)


def _step(H, dt):
    return expm(-1j * H * dt)


def propagate(H_of_t, psi0, tgrid):
    """psi(t_k) on a uniform grid by exponential-midpoint steps."""
    dt = tgrid[1] - tgrid[0]
    out = np.empty((len(tgrid), len(psi0)), complex)
    out[0] = psi0
    for k in range(len(tgrid) - 1):
        out[k + 1] = _step(H_of_t(tgrid[k] + 0.5 * dt), dt) @ out[k]
    return out


def gaussian_probe(tau, sigma):
    return lambda t: np.exp(-0.5 * ((t - tau) / sigma) ** 2)


def gaussian_probe_ft(tau, sigma):
    """e~(mu) = int e(t) e^{i mu t} dt for gaussian_probe."""
    return lambda mu: sigma * math.sqrt(2 * math.pi) * np.exp(1j * mu * tau - 0.5 * (mu * sigma) ** 2)


def flat_top_envelope(t_on, t_ramp, t_flat):
    """0 -> 1 (sin^2 ramp) -> flat -> 1 -> 0 (sin^2 ramp)."""
    def f(t):
        t = np.asarray(t, float)
        x = np.zeros_like(t)
        up = (t >= t_on) & (t < t_on + t_ramp)
        x[up] = np.sin(0.5 * np.pi * (t[up] - t_on) / t_ramp) ** 2
        flat = (t >= t_on + t_ramp) & (t < t_on + t_ramp + t_flat)
        x[flat] = 1.0
        t2 = t_on + t_ramp + t_flat
        dn = (t >= t2) & (t < t2 + t_ramp)
        x[dn] = np.cos(0.5 * np.pi * (t[dn] - t2) / t_ramp) ** 2
        return x
    return f


def trrixs_amplitudes(Hg_of_t, HI_of_t, D_in, D_out, psi_g0, final_basis,
                      tgrid, probe, omega_in, Gamma, omega_out, *, block_size=32):
    """A[f, w] for final_basis columns (at T = tgrid[-1]) and w in omega_out.

    See :func:`trrixs_amplitudes_batch` for the propagation and Fourier rules.
    """
    return trrixs_amplitudes_batch(
        Hg_of_t, HI_of_t, D_in, [D_out], psi_g0, final_basis, tgrid, probe,
        omega_in, Gamma, omega_out, block_size=block_size,
    )[0]


def trrixs_amplitudes_batch(Hg_of_t, HI_of_t, D_in, D_outs, psi_g0, final_basis,
                            tgrid, probe, omega_in, Gamma, omega_out, *, block_size=32):
    """Complex A[polarization, final, frequency] for one driven trajectory.

    D_outs[p] has the same [intermediate, ground] axes as D_in. All channels
    share the initial state, pump, probe, time grid and final basis. The
    caller chooses how to combine channels after coherent time integration.

    Use a uniform time grid and midpoint sources. Integrate emission by the
    trapezoid rule at the supplied frequencies, in their original order.
    At most block_size frequencies share a complex phase buffer at once.
    """
    if (isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer))
            or block_size < 1):
        raise ValueError("block_size must be a positive integer")
    block_size = int(block_size)
    dipoles = np.asarray(D_outs)
    if (dipoles.ndim != 3 or not len(dipoles) or dipoles.shape[1:] != D_in.shape
            or not np.isfinite(dipoles).all()):
        raise ValueError("expected finite D_outs[polarization, intermediate, ground] matching D_in")
    frequencies = np.asarray(omega_out).ravel()
    tgrid = np.asarray(tgrid)
    dt = tgrid[1] - tgrid[0]
    nt = len(tgrid)
    psi = propagate(Hg_of_t, psi_g0, tgrid)
    # intermediate amplitude with source (exponential midpoint)
    dI, dg = D_in.shape
    chi = np.zeros((nt, dI), complex)
    lifetime = 0.5j * Gamma * np.eye(dI)
    for k in range(nt - 1):
        tm = tgrid[k] + 0.5 * dt
        H = HI_of_t(tm) - lifetime
        Uh = _step(H, 0.5 * dt)
        src = D_in @ (0.5 * (psi[k] + psi[k + 1])) * probe(tm) * np.exp(-1j * omega_in * tm)
        chi[k + 1] = Uh @ (Uh @ chi[k] + dt * src)
    del psi
    # Contract D_out^+ chi, then apply B(t) = <f| U_F(T, t). Only the
    # current bras are needed. Their complex conjugation is already in B.
    npol, nf = len(dipoles), final_basis.shape[1]
    adjoints = dipoles.conj().transpose(0, 2, 1).reshape(npol * dg, dI)
    emit = np.empty((nt, npol, nf), complex)
    bras = final_basis.conj().T
    for k in range(nt - 1, -1, -1):
        emission = (adjoints @ chi[k]).reshape(npol, dg)
        emit[k] = emission @ bras.T
        if k:
            bras = bras @ _step(Hg_of_t(tgrid[k] - 0.5 * dt), dt)
    del chi
    # Absorb the trapezoid weights once for all outgoing frequencies.
    emit *= dt
    emit[0] *= 0.5
    emit[-1] *= 0.5
    result = np.empty((len(frequencies), npol * nf), complex)
    phase = np.empty((min(block_size, len(frequencies)), nt), complex)
    for start in range(0, len(frequencies), block_size):
        part = frequencies[start:start + block_size]
        tile = phase[:len(part)]
        np.multiply(part[:, None], tgrid[None, :], out=tile)
        tile *= 1j
        np.exp(tile, out=tile)
        np.matmul(tile, emit.reshape(nt, npol * nf), out=result[start:start + len(part)])
    return result.T.reshape(npol, nf, len(frequencies))
