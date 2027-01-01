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
* The static operators are Hermitian. For a signed photon energy,
  ``O(-omega) = O(omega).conj().T`` component by component.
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
from typing import Iterable, Sequence

import numpy as np

from atomx.angular.coefficients import reduced_cl_j2
from atomx.angular.csf_hamiltonian import twoj
from atomx.angular.recoupling import l_of_kappa
from atomx.angular.wigner import wigner_3j
from atomx.constants import (
    ALPHA,
    BOLTZMANN_EV,
    HARTREE_CM1,
    HARTREE_EV,
    HC_EV_NM,
)
from atomx.numerics.radial_workspace import (
    eval_orbital_pair,
    is_grid_workspace,
    make_grid_workspace,
    workspace_arrays,
)
from atomx.properties.transitions.multipole import (
    radial_eL,
    radial_eL_velocity,
    radial_mL,
)
from atomx.properties.transitions.rates import einstein_A_prefactor

__all__ = [
    "ChiropticalTransition",
    "dipole_matrices_jj",
    "compute_chiroptical_transitions",
    "radiative_transitions_jj",
    "radiative_lifetimes",
    "synthesize_chiroptical_spectrum",
]

_KB_HARTREE_PER_K = BOLTZMANN_EV / HARTREE_EV
_EINSTEIN_PREFACTOR = einstein_A_prefactor(1.0, L=1)


def _spherical_to_cartesian(
    t_m1: np.ndarray, t_0: np.ndarray, t_p1: np.ndarray
) -> np.ndarray:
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


def _real_vector(values, name):
    v = np.asarray(values)
    if (
        v.ndim != 1
        or not v.size
        or v.dtype.kind not in "iuf"
        or not np.all(np.isfinite(v))
    ):
        raise ValueError(f"{name} must be a finite real nonempty vector")
    return v.astype(float, copy=False)


def _finite_scalar(value):
    return (
        np.isscalar(value)
        and np.asarray(value).dtype.kind in "iuf"
        and np.isfinite(value)
    )


def _integer(i):
    return isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))


def _indices(indices, n, name):
    ids = list(indices)
    if any(not _integer(i) or i < 0 or (n is not None and i >= n) for i in ids):
        raise ValueError(f"invalid {name}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate {name}")
    return ids


def _prepare_dipoles(orbitals_dict, bsp_data, spinors, gauge):
    """Tabulate the radial snapshot and group angular entries once per calculation."""
    if gauge not in ("length", "velocity"):
        raise ValueError("gauge must be 'length' or 'velocity'")
    n_basis = len(spinors)
    if not n_basis or len(set(map(tuple, spinors))) != n_basis:
        raise ValueError("spinors must be nonempty and unique")
    gr, grw = workspace_arrays(bsp_data)
    grid = make_grid_workspace(gr.ravel(), grw.ravel())
    if not np.all(np.isfinite(gr)) or not np.all(np.isfinite(grw)) or np.any(gr <= 0):
        raise ValueError("invalid radial quadrature")
    if is_grid_workspace(bsp_data):
        p_sizes = q_sizes = {gr.size}
    else:
        # With kinetic balance the shorter component can be zero-padded
        # to ns. Only the first nsp and nsq coefficients define the basis.
        ns = bsp_data["ns"]
        p_sizes = {ns, bsp_data.get("nsp", ns)}
        q_sizes = {ns, bsp_data.get("nsq", ns)}
    tabulated = {}
    for n, k, m2 in spinors:
        if (
            not all(_integer(x) for x in (n, k, m2))
            or n < 1
            or k == 0
            or n <= l_of_kappa(k)
            or abs(m2) > twoj(k)
            or m2 % 2 == 0
        ):
            raise ValueError(f"invalid spinor {(n, k, m2)}")
        if (n, k) not in tabulated:
            P, Q = orbitals_dict[n, k]
            P = _real_vector(P, "P")
            Q = _real_vector(Q, "Q")
            if P.size not in p_sizes or Q.size not in q_sizes:
                raise ValueError("radial spinor does not match workspace")
            p, q = eval_orbital_pair(P, Q, bsp_data)
            norm = np.sum(grw * (p * p + q * q))
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("radial spinor must have positive finite norm")
            tabulated[n, k] = p.ravel(), q.ravel()

    # At rank one opposite parity selects E1 and equal parity selects M1.
    # <−k_f||C^1||k_i> has the same j-dependent factor as the E1 tensor.
    entries = {}
    for row, (nf, kf, mf) in enumerate(spinors):
        for col, (ni, ki, mi) in enumerate(spinors):
            q = (mf - mi) // 2
            if abs(q) > 1:
                continue
            jf, ji = twoj(kf), twoj(ki)
            angular = (
                (-1) ** ((jf - mf) // 2)
                * wigner_3j(jf, 2, ji, -mf, 2 * q, mi)
                * reduced_cl_j2(jf, 2, ji)
            )
            electric = (l_of_kappa(kf) + l_of_kappa(ki)) % 2 == 1
            angular *= -1 if electric else 0.5 * (kf + ki)
            if angular:
                entries.setdefault((electric, (nf, kf), (ni, ki)), []).append(
                    (q + 1, row, col, angular)
                )
    blocks = []
    for key, values in entries.items():
        coords = np.asarray(values)
        blocks.append((*key, tuple(coords[:, :3].astype(int).T), coords[:, 3]))
    electric_integral = radial_eL if gauge == "length" else radial_eL_velocity

    def at_frequency(omega):
        e1 = np.zeros((3, n_basis, n_basis))
        m1 = np.zeros_like(e1)
        for electric, f, i, idx, angular in blocks:
            args = (*tabulated[i], *tabulated[f], grid)
            if electric:
                e1[idx] = angular * electric_integral(
                    *args, kappa_i=i[1], kappa_f=f[1], omega=omega
                )
            else:
                m1[idx] = angular * radial_mL(
                    *args, omega=None if omega is None else abs(omega)
                )
        return _spherical_to_cartesian(*e1), _spherical_to_cartesian(*m1)

    return at_frequency


def dipole_matrices_jj(
    orbitals_dict: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    bsp_data: dict,
    spinors: Sequence[tuple[int, int, int]],
    *,
    gauge: str = "length",
    omega_ha: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian E1 and M1 arrays in e*a0, shape (3, n_basis, n_basis).

    Spinors are ordered (n, kappa, twice-m) labels with real, orthonormal radial (P,Q)
    in a common B-spline or radial-grid workspace. Omit omega_ha for the
    Hermitian static length operator. A finite-frequency matrix represents
    **one direction** <f|O(E_f-E_i)|i> at a common signed state energy
    difference, including retardation for both multipoles. Use
    :func:`radiative_transitions_jj` for mixed-state spectra.
    """
    if omega_ha is None:
        if gauge == "velocity":
            raise ValueError("velocity gauge requires signed omega_ha")
    elif not _finite_scalar(omega_ha) or omega_ha == 0:
        raise ValueError("omega_ha must be finite and nonzero")
    return _prepare_dipoles(orbitals_dict, bsp_data, spinors, gauge)(omega_ha)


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


def _state_pairs(energies_ha, eigenvectors, lower_indices, upper_indices, min_omega_ha):
    energies = _real_vector(energies_ha, "energies_ha")
    n = len(energies)
    C = np.asarray(eigenvectors, dtype=complex)
    if C.ndim != 2 or C.shape[1] != n or not np.all(np.isfinite(C)):
        raise ValueError("eigenvectors must have one finite column per energy")
    if not np.allclose(C.conj().T @ C, np.eye(n), rtol=0, atol=1e-10):
        raise ValueError("eigenvectors must have orthonormal columns")
    if not _finite_scalar(min_omega_ha) or min_omega_ha < 0:
        raise ValueError("min_omega_ha must be finite and nonnegative")
    lowers = (
        range(n)
        if lower_indices is None
        else _indices(lower_indices, n, "lower_indices")
    )
    uppers = (
        range(n)
        if upper_indices is None
        else _indices(upper_indices, n, "upper_indices")
    )
    pairs = sorted(
        (float(energies[up] - energies[lo]), lo, up)
        for lo in lowers
        for up in uppers
        if energies[up] - energies[lo] > min_omega_ha
    )
    return C, pairs


def _line(omega, lo, up, mu, m):
    ed = float(np.vdot(mu, mu).real)
    md = float(np.vdot(m, m).real)
    strength = ed + md
    # Both vectors are <lo|O(-omega)|up>, so m* carries the reverse direction.
    R = float(np.vdot(m, mu).imag)
    return ChiropticalTransition(
        lower=lo,
        upper=up,
        omega_ha=omega,
        energy_cm1=omega * HARTREE_CM1,
        wavelength_nm=HC_EV_NM / (omega * HARTREE_EV),
        mu_vec=mu.copy(),
        m_vec=m.copy(),
        ed_strength=ed,
        md_strength=md,
        dipole_strength=strength,
        rotatory_strength=R,
        rotatory_strength_ea0_muB=R / (0.5 * ALPHA),
        g_factor=4 * R / strength if strength else 0.0,
        oscillator_strength=(2 / 3) * omega * strength,
        einstein_A_s=_EINSTEIN_PREFACTOR * omega**3 * strength,
    )


def compute_chiroptical_transitions(
    energies_ha: Sequence[float],
    eigenvectors: np.ndarray,
    mu_xyz: np.ndarray,
    m_xyz: np.ndarray,
    *,
    lower_indices: Iterable[int] | None = None,
    upper_indices: Iterable[int] | None = None,
    min_omega_ha: float = 1e-9,
) -> list[ChiropticalTransition]:
    """Contract static Hermitian Cartesian E1/M1 matrices in e*a0.

    Each orthonormal column represents one resolved sublevel. The line list
    contains all selected pairs above min_omega_ha, including dark lines.
    No multiplicity factor is applied. For finite frequency use
    :func:`radiative_transitions_jj`.
    """
    C, pairs = _state_pairs(
        energies_ha, eigenvectors, lower_indices, upper_indices, min_omega_ha
    )

    def transform(operator):
        op = np.asarray(operator, dtype=complex)
        if (
            op.shape != (3, len(C), len(C))
            or not np.all(np.isfinite(op))
            or not np.allclose(op, op.conj().swapaxes(-1, -2), rtol=0, atol=1e-12)
        ):
            raise ValueError(
                "expected finite Hermitian Cartesian matrices matching basis"
            )
        return C.conj().T @ op @ C

    mu, m = transform(mu_xyz), transform(m_xyz)
    return [_line(w, lo, up, mu[:, lo, up], m[:, lo, up]) for w, lo, up in pairs]


def radiative_transitions_jj(
    energies_ha: Sequence[float],
    eigenvectors: np.ndarray,
    orbitals_dict: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    bsp_data: dict,
    spinors: Sequence[tuple[int, int, int]],
    *,
    gauge: str = "length",
    lower_indices: Iterable[int] | None = None,
    upper_indices: Iterable[int] | None = None,
    min_omega_ha: float = 1e-9,
) -> list[ChiropticalTransition]:
    """Retarded E1/M1 lines for mixed one-electron states in a jj basis.

    Each orthonormal column is one resolved state. The electric operator in
    either gauge uses the same E_lower-E_upper for every orbital contribution
    to the line. M1 uses its magnitude. No equality of one-body gauges is
    assumed in nonlocal fields or incomplete spaces.
    """
    C, pairs = _state_pairs(
        energies_ha, eigenvectors, lower_indices, upper_indices, min_omega_ha
    )
    if len(spinors) != len(C):
        raise ValueError("spinors must match the eigenvector basis")
    operators = _prepare_dipoles(orbitals_dict, bsp_data, spinors, gauge)
    # Reuse radial integrals only for identical frequencies, without rounding
    # nearby lines or retaining an O(n_lines * n_basis**2) operator bank.
    lines = []
    previous = None
    for omega, lo, up in pairs:
        if omega != previous:
            mu, m = operators(-omega)
            previous = omega
        bra, ket = C[:, lo].conj(), C[:, up]
        lines.append(_line(omega, lo, up, (mu @ ket) @ bra, (m @ ket) @ bra))
    return lines


def _check_lines(transitions, energies=None):
    if iter(transitions) is transitions:
        raise ValueError("expected a reusable sequence of transitions")
    seen = set()
    n = None if energies is None else len(energies)
    for tr in transitions:
        lo, up = tr.lower, tr.upper
        _indices((lo, up), n, "transition indices")
        if (lo, up) in seen:
            raise ValueError("duplicate transition")
        seen.add((lo, up))
        if not np.all(
            np.isfinite(
                (
                    tr.omega_ha,
                    tr.einstein_A_s,
                    tr.oscillator_strength,
                    tr.g_factor,
                    tr.wavelength_nm,
                )
            )
        ) or (
            tr.omega_ha <= 0
            or tr.einstein_A_s < 0
            or tr.oscillator_strength < 0
            or tr.wavelength_nm <= 0
            or abs(tr.g_factor) > 2 + 1e-12
        ):
            raise ValueError("invalid transition data")
        if energies is not None and not np.isclose(
            energies[up] - energies[lo], tr.omega_ha, rtol=1e-12, atol=0
        ):
            raise ValueError("line inconsistent with energies_ha")
    return seen


def radiative_lifetimes(
    transitions: Sequence[ChiropticalTransition],
    upper_indices: Iterable[int] | None = None,
    *,
    energies_ha: Sequence[float] | None = None,
    min_omega_ha: float = 1e-9,
) -> dict[int, float]:
    """Return 1/sum(A) in seconds for the supplied branches of each upper state.

    Supply energies_ha to require every downward pair above min_omega_ha
    within the specified state space, including dark pairs. Without that
    check, filtering can give partial lifetimes only. A represented state
    with zero total rate has infinite radiative lifetime.
    """
    energies = None if energies_ha is None else _real_vector(energies_ha, "energies_ha")
    if not _finite_scalar(min_omega_ha) or min_omega_ha < 0:
        raise ValueError("min_omega_ha must be finite and nonnegative")
    pairs = _check_lines(transitions, energies)
    available = {tr.upper for tr in transitions}
    selected = (
        sorted(available)
        if upper_indices is None
        else _indices(
            upper_indices, None if energies is None else len(energies), "upper_indices"
        )
    )
    if not available.issuperset(selected):
        raise ValueError("upper state missing from transition list")
    totals = dict.fromkeys(selected, 0.0)
    if energies is not None:
        for up in selected:
            if any(
                (lo, up) not in pairs
                for lo in np.flatnonzero(energies[up] - energies > min_omega_ha)
            ):
                raise ValueError("incomplete downward transition list")
    for tr in transitions:
        if tr.upper in totals:
            totals[tr.upper] += tr.einstein_A_s
    return {u: 1 / rate if rate else float("inf") for u, rate in totals.items()}


def _populations(energies, mode, temperature_K, initial_indices, populations):
    n = len(energies)
    if populations is not None:
        if initial_indices is not None:
            raise ValueError("specify either initial_indices or populations")
        weights = _real_vector(populations, "populations")
        if (
            len(weights) != n
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0)
        ):
            raise ValueError(
                "populations must give one nonnegative probability per state and sum to one"
            )
        return dict(enumerate(weights.tolist()))
    if initial_indices is None:
        if mode == "emission":
            raise ValueError(
                "emission requires explicit initial_indices or populations"
            )
        initial_indices = range(n)
    states = _indices(initial_indices, n, "initial_indices")
    if not states:
        raise ValueError("empty initial_indices")
    energies = energies[states]
    boltz = np.exp(-(energies - energies.min()) / (_KB_HARTREE_PER_K * temperature_K))
    return dict(zip(states, (boltz / boltz.sum()).tolist(), strict=True))


def synthesize_chiroptical_spectrum(
    transitions: Sequence[ChiropticalTransition],
    energies_ha: Sequence[float],
    grid_nm: np.ndarray,
    *,
    mode: str = "emission",
    temperature_K: float = 298.15,
    initial_indices: Iterable[int] | None = None,
    populations: Sequence[float] | None = None,
    fwhm_nm: float = 10.0,
    lineshape: str = "gaussian",
    g_intensity_threshold: float = 1e-12,
) -> dict[str, np.ndarray | dict[int, float]]:
    """Synthesize absolute line-weight spectra from a fixed initial ensemble.

    Specify an incoherent probability vector over all state columns, or a
    Boltzmann ensemble over initial_indices. Absorption defaults to the full
    state space. Emission needs explicit preparation. Dark and filtered-out
    states retain their population. Gaussian and Lorentzian profiles have
    unit area on the full wavelength axis, without finite-window rescaling.

    intensity is the population-weighted f/nm for absorption or photon rate
    per nm (s^-1 nm^-1) for emission. differential is left minus right,
    g_spectrum = 2*differential/intensity above a relative intensity floor.
    weights maps the prepared state indices to their probabilities.
    """
    if mode not in ("emission", "absorption"):
        raise ValueError("mode must be 'emission' or 'absorption'")
    if not _finite_scalar(temperature_K) or temperature_K <= 0:
        raise ValueError("temperature_K must be finite and positive")
    if not _finite_scalar(fwhm_nm) or fwhm_nm <= 0:
        raise ValueError("fwhm_nm must be finite and positive")
    if lineshape not in ("gaussian", "lorentzian"):
        raise ValueError(f"unsupported lineshape {lineshape!r}")
    if not _finite_scalar(g_intensity_threshold) or not 0 <= g_intensity_threshold <= 1:
        raise ValueError("g_intensity_threshold must be in [0, 1]")
    energies = _real_vector(energies_ha, "energies_ha")
    wl = _real_vector(grid_nm, "grid_nm")
    if np.any(wl <= 0) or np.any(np.diff(wl) <= 0):
        raise ValueError("grid_nm must be positive and strictly increasing")
    weights = _populations(energies, mode, temperature_K, initial_indices, populations)
    _check_lines(transitions, energies)
    intensity, differential = np.zeros_like(wl), np.zeros_like(wl)
    sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = 0.5 * fwhm_nm

    for tr in transitions:
        if mode == "emission":
            area = weights.get(tr.upper, 0.0) * tr.einstein_A_s
        else:
            area = weights.get(tr.lower, 0.0) * tr.oscillator_strength
        if not area:
            continue
        dx = wl - tr.wavelength_nm
        if lineshape == "gaussian":
            prof = np.exp(-0.5 * (dx / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
        else:
            prof = (gamma / np.pi) / (dx * dx + gamma * gamma)
        intensity += area * prof
        differential += (0.5 * tr.g_factor * area) * prof

    mask = (intensity > 0) & (intensity >= g_intensity_threshold * intensity.max())
    g_spec = np.divide(2 * differential, intensity, out=np.zeros_like(wl), where=mask)
    return {
        "grid_nm": wl,
        "intensity": intensity,
        "differential": differential,
        "g_spectrum": g_spec,
        "weights": weights,
    }
