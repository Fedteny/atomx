"""Cluster-multiplet final states in band RIXS (R5 surpass increment).

exciting/BRIXS resolve RIXS final states as transition-space BSE excitons
(band particle-hole pairs; no local d-d multiplets). This module upgrades the
final-state resolution to **local cluster CI multiplets** while keeping the
photoelectron band-resolved — the "spectator + local multiplet" channel that
band-structure RIXS codes cannot represent::

    |i>   = |g; d^n>                       (cluster ground, filled valence sea)
    |int> = |nu_c; d^n + core hole> + |k>  (absorption: core -> band k)
    |f>   = |mu; d^{n-1}> + |k>            (emission: local d fills core hole)

    A(k, mu; w_in) = p1_k * sum_nu  <mu|D2|nu_c> <nu_c|g>
                                    --------------------------------------
                                    w_in - eps_k - E_nu_c + i*Gamma

    I(w_loss; w_in) = sum_{k,mu} |A(k,mu)|^2
                      * delta(w_loss - (E_mu - E_g) - eps_k)

Physical content
----------------
* Final-state multiplets |mu> carry the full Slater-Condon / ligand-field /
  SOC structure of the d^{n-1} shell (built by the caller, e.g.
  ``charge_transfer_multiplet`` machinery), weighted by the local projection
  of the valence sea — this is the multiplet physics BRIXS's optical BSE
  final states lack.
* The photoelectron keeps its band dispersion eps_k: each multiplet line
  acquires a band recoil, so multiplet excitations *disperse* with the
  spectator momentum.
* The intermediate core-hole propagation |nu_c> keeps ground-state overlap
  <nu_c|g> (sudden approximation): core-hole-induced multiplet mixing
  interferes inside the KH denominator.

Internal gates (verified in tests/test_cluster_band_rixs.py)
------------------------------------------------------------
1. Closure: sum_mu |<mu|d_{i sigma}|g>|^2 == <g|d^+_{i sigma} d_{i sigma}|g>.
2. Sum rule: int d(w_loss) I == sum_k |p1_k|^2 ||D2 G_k g||^2 with
   G_k = [(w_in - eps_k) I - H_c + i*Gamma]^-1, at any w_in (the KH
   resolvent stays on the left of D2^+ D2; no cross-state collapse
   assumed). Verified against the analytic in-grid Lorentzian mass.
3. Multiplet-free limit: U = U' = J = 0, no core-hole perturbation collapses
   the loss spectrum to a single line at eps_k - eps_d (band RIXS reduction).
4. Multi-nu interference: two-state core-hole mixing reproduced by direct
   eigen-sum reference.

Units: all energies in Hartree unless noted; dipole factors carry whatever
units the caller's p1/p2 use (they factorize out of the gates).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpectatorInputs:
    """Diagonalized cluster pieces for the spectator-multiplet KH amplitude.

    Attributes
    ----------
    evals_c : (n_nu,) float
        Eigenenergies of the d^n + core-hole intermediate Hamiltonian H_c.
    evecs_c : (n_nu, n_nu) complex
        Columns are the |nu_c> eigenstates in the n_electron basis of |g>.
    overlap_g : (n_nu,) complex
        <nu_c|g>: overlap of intermediate eigenstates with the d^n ground
        state (sudden approximation; = evecs_c^dagger @ g).
    dip2_fm : (n_mu, n_nu) complex
        <mu|D2|nu_c> emission-leg matrix elements, mu over d^{n-1}
        multiplet states.
    evals_f : (n_mu,) float
        Multiplet energies E_mu of the d^{n-1} final shell.
    e_g : float
        Ground-state energy E_g of the d^n shell (energy zero of the loss).
    """

    evals_c: np.ndarray
    evecs_c: np.ndarray
    overlap_g: np.ndarray
    dip2_fm: np.ndarray
    evals_f: np.ndarray
    e_g: float


def spectator_amplitudes(
    inp: SpectatorInputs,
    omega_in: complex | float,
    eps_k: np.ndarray,
    p1_k: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """KH amplitudes A[k, mu] at fixed incoming energy.

    Parameters
    ----------
    omega_in : float or complex
        Incoming photon energy (Hartree). Pass ``w + 1j*0`` explicitly; the
        core-hole lifetime broadening ``gamma`` is added inside.
    eps_k : (nk,) float
        Band energies of the spectator photoelectron.
    p1_k : (nk,) complex
        Core -> band absorption dipoles.
    gamma : float
        Core-hole lifetime width (Hartree), enters as ``+ 1j*gamma``.
    """
    omega_in = complex(omega_in)
    # KH denominator per (k, nu): the intermediate state carries the
    # spectator electron's band energy, w_in - eps_k - E_nu_c + i*Gamma.
    denom_kn = (omega_in - eps_k[:, None] - inp.evals_c[None, :]
                + 1j * gamma)                                   # (nk, n_nu)
    w_knu = inp.overlap_g[None, :] / denom_kn                   # (nk, n_nu)
    # M[k, mu] = sum_nu dip2_fm[mu, nu] * overlap[nu] / denom_knu
    m_kmu = w_knu @ inp.dip2_fm.conj().T                        # (nk, n_mu)
    return p1_k[:, None] * m_kmu


def loss_spectrum(
    amps: np.ndarray,
    inp: SpectatorInputs,
    eps_k: np.ndarray,
    omega_loss: np.ndarray,
    eta_loss: float,
) -> np.ndarray:
    """Broadened RIXS loss spectrum I(w_loss) at fixed incoming energy.

    Lorentzian folding of each (k, mu) line at
    ``w_loss = (E_mu - E_g) + eps_k`` with width ``eta_loss``.
    """
    w_lines = (inp.evals_f[None, :] - inp.e_g) + eps_k[:, None]   # (nk, n_mu)
    weights = np.abs(amps) ** 2
    dw = omega_loss[:, None] - w_lines.ravel()[None, :]
    lor = eta_loss / (np.pi * (dw * dw + eta_loss * eta_loss))
    return lor @ weights.ravel()


def overlap_and_dipoles(
    h_c: np.ndarray,
    g: np.ndarray,
    annihilators: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalize H_c and build (overlap_g, dip2_fm) from raw operators.

    Parameters
    ----------
    h_c : (n, n) complex
        d^n + core-hole Hamiltonian in the same n-electron basis as ``g``.
    g : (n,) complex
        Ground-state eigenvector of the core-hole-free d^n Hamiltonian.
    annihilators : (n_mu, n_final) complex
        Rows are final-state multiplet projectors ``<mu| d_{i sigma}``
        (maps the n-electron space to the (n-1)-electron multiplet space).

    Returns
    -------
    evals_c, overlap_g, dip2_fm, evecs_c
    """
    evals_c, evecs_c = np.linalg.eigh(h_c)
    overlap_g = evecs_c.conj().T @ g
    dip2_fm = annihilators @ evecs_c
    return evals_c, overlap_g, dip2_fm, evecs_c
