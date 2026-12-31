"""Relativistic electric/magnetic dipole matrices and chiroptical observables.

Computes signed single-electron electric dipole (E1) and relativistic magnetic
dipole (M1) Cartesian operator matrices in the m-scheme jj-spinor basis, and
evaluates absorption, emission, radiative lifetimes, rotatory strengths, and
dissymmetry factors (CD / CPL) for complex-valued eigenstates (e.g. chiral
lanthanide complexes under low-symmetry crystal fields).

Conventions (atomic units: hbar = m_e = e = 1, electron charge q_e = -1)
------------------------------------------------------------------------
* Electric dipole operator: ``mu = -r`` (in ``e * a_0``).
* Relativistic magnetic dipole operator: ``m_tilde = m / c = -1/2 (r x alpha)``
  (in ``e * a_0``, matching ``mu`` so that E1 and M1 share the same Einstein-A
  prefactor ``(4/3) alpha^3 omega^3``). In the non-relativistic limit,
  ``m_tilde -> -(alpha / 2) (L + 2 S)``, so for a 1s_{1/2} (m=+1/2) electron
  ``<m_tilde_z> -> -alpha / 2 = -mu_B``.
* Both ``mu`` and ``m_tilde`` are Hermitian Cartesian vector operators.
* Rotatory strength for transition ``lower <-> upper``:
      ``R = Im( <lower| mu |upper> . <upper| m_tilde |lower> )``
  in ``(e * a_0)^2`` (and ``R_ea0_muB = R / (alpha / 2)`` in ``e * a_0 * mu_B``).
  With this standard Rosenfeld convention, the same transition has the same
  chiroptical sign in CD (absorption) and CPL (emission), and the dissymmetry
  factor ``g = 4 R / D`` (with ``D = |mu|^2 + |m_tilde|^2``) is bounded by
  ``|g| <= 2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from atomx.angular.coefficients import reduced_cl_j2
from atomx.angular.csf_hamiltonian import twoj
from atomx.angular.recoupling import l_of_kappa
from atomx.angular.wigner import wigner_3j
from atomx.constants import ALPHA, AU_RATE_PER_S, HARTREE_CM1, HARTREE_EV
from atomx.properties.transitions.multipole import (
    radial_eL,
    radial_eL_velocity,
    radial_mL,
)

__all__ = [
    "ChiropticalTransition",
    "dipole_matrices_jj",
    "compute_chiroptical_transitions",
    "radiative_lifetimes",
    "synthesize_chiroptical_spectrum",
]

# Boltzmann constant in Hartree / K (CODATA: k_B / E_h)
_KB_HARTREE_PER_K = 3.1668115634556e-6
# hc in eV * nm
_HC_EV_NM = 1239.8419843320026


def _spherical_to_cartesian(t_m1: np.ndarray, t_0: np.ndarray,
                            t_p1: np.ndarray) -> np.ndarray:
    """Convert spherical rank-1 tensor components (q=-1, 0, +1) to (x, y, z).

    Uses Condon-Shortley spherical basis:
        T_x = (T_{-1} - T_{+1}) / sqrt(2)
        T_y = i (T_{-1} + T_{+1}) / sqrt(2)
        T_z = T_0
    """
    inv_s2 = 1.0 / np.sqrt(2.0)
    tx = (t_m1 - t_p1) * inv_s2
    ty = 1j * (t_m1 + t_p1) * inv_s2
    tz = t_0.astype(np.complex128, copy=True)
    return np.stack([tx, ty, tz], axis=0)


def _angular_e1_q(kappa_f: int, m2_f: int, kappa_i: int, m2_i: int,
                  q: int) -> float:
    """Signed <kappa_f m_f | C^(1)_q | kappa_i m_i> for E1."""
    if m2_f - m2_i != 2 * q:
        return 0.0
    if (l_of_kappa(kappa_f) + l_of_kappa(kappa_i) + 1) % 2 != 0:
        return 0.0
    tjf, tji = twoj(kappa_f), twoj(kappa_i)
    red = reduced_cl_j2(tjf, 2, tji)
    if red == 0.0:
        return 0.0
    w3 = wigner_3j(tjf, 2, tji, -m2_f, 2 * q, m2_i)
    if w3 == 0.0:
        return 0.0
    phase = -1.0 if ((tjf - m2_f) // 2) % 2 else 1.0
    return float(phase * w3 * red)


def _angular_m1_q(kappa_f: int, m2_f: int, kappa_i: int, m2_i: int,
                  q: int) -> float:
    """Signed angular factor for relativistic M1 operator -1/2 (r x alpha).

    Combined with ``radial_mL(P_i, Q_i, P_f, Q_f, bsp_data, L=1)``, yields
    ``<f | -1/2 (r x alpha)_q | i>`` in atomic units (``e * a_0``).
    Verified digit-exact against direct quadrature of
    ``1/2 (sigma - (sigma . r_hat) r_hat)`` and the non-relativistic
    Lande g-factor limit ``<1s1/2, +1/2 | m_tilde_z | 1s1/2, +1/2> -> -alpha/2``.
    """
    if m2_f - m2_i != 2 * q:
        return 0.0
    if (l_of_kappa(kappa_f) + l_of_kappa(kappa_i)) % 2 != 0:
        return 0.0
    tjf, tji = twoj(kappa_f), twoj(kappa_i)
    red = reduced_cl_j2(tjf, 2, tji)
    if red == 0.0:
        return 0.0
    w3 = wigner_3j(tjf, 2, tji, -m2_f, 2 * q, m2_i)
    if w3 == 0.0:
        return 0.0
    phase = -1.0 if ((tjf - m2_f) // 2) % 2 else 1.0
    return float(0.5 * (kappa_f + kappa_i) * phase * w3 * red)


def dipole_matrices_jj(
    orbitals_dict: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
    bsp_data: dict,
    spinors: Sequence[Tuple[int, int, int]],
    *,
    gauge: str = "length",
    orbital_energies: Optional[Dict[Tuple[int, int], float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build Hermitian Cartesian E1 (``mu = -r``) and M1 (``m/c``) matrices.

    Parameters
    ----------
    orbitals_dict : dict {(n, kappa): (P, Q)}
        Radial spinor components (B-spline coefficients or tabulated grids
        matching ``bsp_data``).
    bsp_data : dict
        Radial workspace accepted by :mod:`atomx.properties.transitions.multipole`.
    spinors : sequence of (n, kappa, m2)
        Ordered m-scheme spinor basis labels (twice-m convention). Every
        subshell ``(n, kappa)`` must exist in ``orbitals_dict``.
    gauge : {"length", "velocity"}
        Electric dipole gauge. ``"velocity"`` requires ``orbital_energies``
        keyed by ``(n, kappa)`` in Hartree and is evaluated at the subshell
        energy difference ``omega = E_f - E_i``.
    orbital_energies : dict {(n, kappa): E_ha}, optional
        Required when ``gauge == "velocity"``.

    Returns
    -------
    mu_xyz : ndarray of complex128, shape (3, N, N)
        Electric dipole operator ``mu = -r`` in ``e * a_0``.
    m_xyz : ndarray of complex128, shape (3, N, N)
        Relativistic magnetic dipole operator ``m/c = -1/2 (r x alpha)``
        in ``e * a_0``.
    """
    if gauge not in ("length", "velocity"):
        raise ValueError(f"gauge must be 'length' or 'velocity', got {gauge!r}")
    if gauge == "velocity" and orbital_energies is None:
        raise ValueError("orbital_energies is required for velocity gauge")

    n_sp = len(spinors)
    e1_sph = {q: np.zeros((n_sp, n_sp), dtype=np.complex128) for q in (-1, 0, 1)}
    m1_sph = {q: np.zeros((n_sp, n_sp), dtype=np.complex128) for q in (-1, 0, 1)}

    # Validate subshell presence fail-closed and cache radial integrals per pair
    subshells = sorted({(n, k) for (n, k, _) in spinors})
    for key in subshells:
        if key not in orbitals_dict:
            raise KeyError(f"missing radial orbital for subshell {key}")
        if gauge == "velocity" and key not in orbital_energies:
            raise KeyError(f"missing orbital energy for subshell {key}")

    re1_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
    rm1_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}

    def get_re1(kf_key: Tuple[int, int], ki_key: Tuple[int, int]) -> float:
        pair = (kf_key, ki_key)
        if pair not in re1_cache:
            Pi, Qi = orbitals_dict[ki_key]
            Pf, Qf = orbitals_dict[kf_key]
            if gauge == "length":
                val = radial_eL(Pi, Qi, Pf, Qf, bsp_data, L=1)
            else:
                omega = orbital_energies[kf_key] - orbital_energies[ki_key]
                if abs(omega) < 1e-14:
                    val = 0.0
                else:
                    val = radial_eL_velocity(
                        Pi, Qi, Pf, Qf, bsp_data, L=1,
                        kappa_i=ki_key[1], kappa_f=kf_key[1], omega=omega,
                    )
            re1_cache[pair] = float(val)
        return re1_cache[pair]

    def get_rm1(kf_key: Tuple[int, int], ki_key: Tuple[int, int]) -> float:
        pair = (kf_key, ki_key)
        if pair not in rm1_cache:
            Pi, Qi = orbitals_dict[ki_key]
            Pf, Qf = orbitals_dict[kf_key]
            rm1_cache[pair] = float(radial_mL(Pi, Qi, Pf, Qf, bsp_data, L=1))
        return rm1_cache[pair]

    for row, (nf, kf, m2f) in enumerate(spinors):
        for col, (ni, ki, m2i) in enumerate(spinors):
            q2 = m2f - m2i
            if q2 not in (-2, 0, 2):
                continue
            q = q2 // 2
            ang_e = _angular_e1_q(kf, m2f, ki, m2i, q)
            if ang_e != 0.0:
                # mu = -r => negative sign on r * C^(1)_q
                e1_sph[q][row, col] = -ang_e * get_re1((nf, kf), (ni, ki))
            ang_m = _angular_m1_q(kf, m2f, ki, m2i, q)
            if ang_m != 0.0:
                m1_sph[q][row, col] = ang_m * get_rm1((nf, kf), (ni, ki))

    mu_xyz = _spherical_to_cartesian(e1_sph[-1], e1_sph[0], e1_sph[1])
    m_xyz = _spherical_to_cartesian(m1_sph[-1], m1_sph[0], m1_sph[1])
    return mu_xyz, m_xyz


@dataclass(frozen=True)
class ChiropticalTransition:
    """Single-line radiative and chiroptical transition record."""

    lower: int
    upper: int
    omega_ha: float
    energy_cm1: float
    wavelength_nm: float
    mu_vec: np.ndarray
    m_vec: np.ndarray
    ed_strength: float
    md_strength: float
    dipole_strength: float
    rotatory_strength: float
    rotatory_strength_ea0_muB: float
    g_factor: float
    oscillator_strength: float
    einstein_A_s: float


def compute_chiroptical_transitions(
    energies_ha: Sequence[float],
    eigenvectors: np.ndarray,
    mu_xyz: np.ndarray,
    m_xyz: np.ndarray,
    *,
    lower_indices: Optional[Iterable[int]] = None,
    upper_indices: Optional[Iterable[int]] = None,
    min_omega_ha: float = 1e-9,
) -> List[ChiropticalTransition]:
    """Evaluate E1/M1 radiative and chiroptical lines between eigenstates.

    Parameters
    ----------
    energies_ha : sequence of float, length N
        State energies in Hartree.
    eigenvectors : ndarray of complex128, shape (N_basis, N)
        Orthonormal columns representing the eigenstates in the basis of
        ``mu_xyz`` and ``m_xyz``.
    mu_xyz, m_xyz : ndarray, shape (3, N_basis, N_basis)
        Hermitian Cartesian electric and magnetic dipole operators in ``e*a_0``.
    lower_indices, upper_indices : iterable of int, optional
        Restrict transition pairs; by default all pairs with
        ``E[upper] - E[lower] > min_omega_ha`` are evaluated.
    min_omega_ha : float
        Minimum transition energy in Hartree.

    Returns
    -------
    list of ChiropticalTransition
        Sorted by ascending ``omega_ha``.
    """
    E = np.asarray(energies_ha, dtype=float)
    C = np.asarray(eigenvectors, dtype=np.complex128)
    n_states = E.shape[0]
    if C.ndim != 2 or C.shape[1] != n_states:
        raise ValueError(
            f"eigenvectors shape {C.shape} incompatible with {n_states} energies"
        )
    if mu_xyz.shape != (3, C.shape[0], C.shape[0]):
        raise ValueError(f"mu_xyz shape {mu_xyz.shape} incompatible with basis")
    if m_xyz.shape != (3, C.shape[0], C.shape[0]):
        raise ValueError(f"m_xyz shape {m_xyz.shape} incompatible with basis")

    # Transform dipole matrices into eigenstate basis: O_eig[a, l, u] = <l|O_a|u>
    mu_eig = np.einsum("il,aij,ju->alu", C.conj(), mu_xyz, C)
    m_eig = np.einsum("il,aij,ju->alu", C.conj(), m_xyz, C)

    lowers = list(range(n_states)) if lower_indices is None else list(lower_indices)
    uppers = list(range(n_states)) if upper_indices is None else list(upper_indices)

    mu_b_au = 0.5 * ALPHA
    einstein_pref = (4.0 / 3.0) * (ALPHA ** 3) * AU_RATE_PER_S

    lines: List[ChiropticalTransition] = []
    for lo in lowers:
        for up in uppers:
            omega = float(E[up] - E[lo])
            if omega <= min_omega_ha:
                continue
            mu_lu = mu_eig[:, lo, up]
            m_lu = m_eig[:, lo, up]
            m_ul = m_eig[:, up, lo]
            ed = float(np.vdot(mu_lu, mu_lu).real)
            md = float(np.vdot(m_lu, m_lu).real)
            D = ed + md
            # Rosenfeld: R = Im( <l|mu|u> . <u|m_tilde|l> )
            R = float(np.imag(np.dot(mu_lu, m_ul)))
            g = (4.0 * R / D) if D > 0.0 else 0.0
            f_osc = (2.0 / 3.0) * omega * D
            A_s = einstein_pref * (omega ** 3) * D
            wl_nm = _HC_EV_NM / (omega * HARTREE_EV)
            lines.append(
                ChiropticalTransition(
                    lower=lo,
                    upper=up,
                    omega_ha=omega,
                    energy_cm1=omega * HARTREE_CM1,
                    wavelength_nm=wl_nm,
                    mu_vec=mu_lu,
                    m_vec=m_lu,
                    ed_strength=ed,
                    md_strength=md,
                    dipole_strength=D,
                    rotatory_strength=R,
                    rotatory_strength_ea0_muB=R / mu_b_au,
                    g_factor=g,
                    oscillator_strength=f_osc,
                    einstein_A_s=A_s,
                )
            )
    lines.sort(key=lambda t: (t.omega_ha, t.lower, t.upper))
    return lines


def radiative_lifetimes(
    transitions: Sequence[ChiropticalTransition],
    upper_indices: Optional[Iterable[int]] = None,
) -> Dict[int, float]:
    """Compute radiative lifetime ``tau_u = 1 / sum_l A_{u->l}`` in seconds."""
    totals: Dict[int, float] = {}
    if upper_indices is not None:
        for u in upper_indices:
            totals[int(u)] = 0.0
    for tr in transitions:
        if upper_indices is None or tr.upper in totals:
            totals[tr.upper] = totals.get(tr.upper, 0.0) + tr.einstein_A_s
    return {u: (1.0 / rate if rate > 0.0 else float("inf"))
            for u, rate in totals.items()}


def synthesize_chiroptical_spectrum(
    transitions: Sequence[ChiropticalTransition],
    energies_ha: Sequence[float],
    grid_nm: np.ndarray,
    *,
    mode: str = "emission",
    temperature_K: float = 298.15,
    fwhm_nm: float = 10.0,
    lineshape: str = "gaussian",
    g_intensity_threshold: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Synthesize Boltzmann-weighted total and differential (CD/CPL) spectra.

    Parameters
    ----------
    transitions : sequence of ChiropticalTransition
        Line list from :func:`compute_chiroptical_transitions`.
    energies_ha : sequence of float
        All state energies in Hartree (used for Boltzmann initial-state weights).
    grid_nm : ndarray
        Wavelength grid in nm.
    mode : {"emission", "absorption"}
        ``"emission"`` weights by upper-state Boltzmann population and Einstein
        ``A`` rate (producing PL and CPL); ``"absorption"`` weights by
        lower-state Boltzmann population and oscillator strength (producing
        UV-Vis and CD).
    temperature_K : float
        Temperature in Kelvin (> 0).
    fwhm_nm : float
        Full width at half maximum in nm (> 0).
    lineshape : {"gaussian", "lorentzian"}
        Broadening profile normalized to unit area in nm.
    g_intensity_threshold : float
        Relative floor (fraction of peak intensity) below which ``g_spectrum``
        is set to zero to avoid dividing by numerical noise.

    Returns
    -------
    dict
        Keys: ``"grid_nm"``, ``"intensity"``, ``"differential"``,
        ``"g_spectrum"`` (defined as ``4 * differential / intensity`` where
        ``intensity`` uses ``D`` and ``differential`` uses ``R``, matching
        ``g = 4 R / D``), and ``"weights"``.
    """
    if mode not in ("emission", "absorption"):
        raise ValueError(f"mode must be 'emission' or 'absorption', got {mode!r}")
    if temperature_K <= 0:
        raise ValueError("temperature_K must be positive")
    if fwhm_nm <= 0:
        raise ValueError("fwhm_nm must be positive")
    if lineshape not in ("gaussian", "lorentzian"):
        raise ValueError(f"unsupported lineshape {lineshape!r}")

    E = np.asarray(energies_ha, dtype=float)
    wl = np.asarray(grid_nm, dtype=float)
    intensity = np.zeros_like(wl, dtype=float)
    differential = np.zeros_like(wl, dtype=float)

    if not transitions:
        return {
            "grid_nm": wl,
            "intensity": intensity,
            "differential": differential,
            "g_spectrum": np.zeros_like(wl, dtype=float),
            "weights": {},
        }

    init_states = sorted({tr.upper if mode == "emission" else tr.lower
                          for tr in transitions})
    e_init = np.array([E[s] for s in init_states], dtype=float)
    e_min = float(np.min(e_init))
    kT = _KB_HARTREE_PER_K * temperature_K
    boltz = np.exp(-(e_init - e_min) / kT)
    boltz /= np.sum(boltz)
    weights = {s: float(w) for s, w in zip(init_states, boltz, strict=True)}

    sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = 0.5 * fwhm_nm

    for tr in transitions:
        w = weights[tr.upper if mode == "emission" else tr.lower]
        if w == 0.0:
            continue
        dx = wl - tr.wavelength_nm
        if lineshape == "gaussian":
            prof = np.exp(-0.5 * (dx / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
        else:
            prof = (gamma / np.pi) / (dx * dx + gamma * gamma)

        # Keep common spectral factor so differential / intensity -> R / D
        scale = w * (tr.omega_ha ** 3) if mode == "emission" else w * tr.omega_ha
        intensity += scale * tr.dipole_strength * prof
        differential += scale * tr.rotatory_strength * prof

    peak = float(np.max(intensity)) if intensity.size else 0.0
    g_spec = np.zeros_like(wl, dtype=float)
    if peak > 0.0:
        mask = intensity >= g_intensity_threshold * peak
        g_spec[mask] = 4.0 * differential[mask] / intensity[mask]

    return {
        "grid_nm": wl,
        "intensity": intensity,
        "differential": differential,
        "g_spectrum": g_spec,
        "weights": weights,
    }
