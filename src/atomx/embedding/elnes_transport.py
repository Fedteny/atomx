"""Collect one isotropic core loss and add independent low-loss events.

The electron beam is parallel. Use relativistic free-particle kinematics
with a scalar Coulomb Born kernel. No diffraction, transverse interaction,
angular redistribution by other events or repeated core excitations.
"""

from dataclasses import dataclass

import numpy as np

from atomx.constants import ALPHA_SQ, HARTREE_EV


def _nonnegative(values):
    a = np.asarray(values)
    if np.iscomplexobj(a) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("expected finite nonnegative real values")
    return a.astype(float, copy=False)


def annular_sticks(loss_eV, q_bohr_inv, structure, *, beam_eV, inner_mrad, outer_mrad):
    """Angular integral of (kf/ki) S(q,loss)/q⁴ per transition, relative units.

    Supply positive losses [stick], strictly positive momenta [q] and
    direction-averaged S [q,stick]. Do not pass a q=0 dipole row. The result
    retains the input transition normalization without an absolute cross
    section prefactor. Linearly interpolate S/q² against x=q² and integrate
    exactly on each segment, using dΩ = π dx/(ki kf). No extrapolation.
    """
    loss, q, s = map(_nonnegative, (loss_eV, q_bohr_inv, structure))
    if (
        q.ndim != 1
        or q.size < 2
        or q[0] == 0
        or np.any(np.diff(q) <= 0)
        or loss.ndim != 1
        or not loss.size
        or s.shape != (q.size, loss.size)
    ):
        raise ValueError("expected positive increasing q and S[q,stick]")
    if (
        not np.isfinite(beam_eV)
        or not 0 < loss.min() <= loss.max() < beam_eV
        or not 0 <= inner_mrad < outer_mrad <= 1000 * np.pi
    ):
        raise ValueError("invalid loss, beam energy or angular aperture")
    ti = beam_eV / HARTREE_EV
    de = loss / HARTREE_EV
    tf = ti - de
    ki = np.sqrt(ti * (2 + ALPHA_SQ * ti))
    kf = np.sqrt(tf * (2 + ALPHA_SQ * tf))
    # Rationalize ki-kf to resolve the forward, small-loss limit.
    dk = de * (2 + ALPHA_SQ * (ti + tf)) / (ki + kf)
    lo, hi = (
        dk**2 + 4 * ki * kf * np.sin(theta / 2000) ** 2
        for theta in (inner_mrad, outer_mrad)
    )
    x = q**2
    if lo.min() < x[0] or hi.max() > x[-1]:
        raise ValueError("annulus extends outside the tabulated positive q range")
    integral = np.zeros_like(loss)
    for j in range(q.size - 1):
        a, b = x[j : j + 2]
        left = np.clip(lo, a, b)
        right = np.clip(hi, a, b)
        y0, y1 = s[j] / a, s[j + 1] / b
        slope = (y1 - y0) / (b - a)
        span = right - left
        log_ratio = np.log1p(span / left)
        integral += (y0 + slope * (left - a)) * log_ratio + slope * (
            span - left * log_ratio
        )
    return np.pi / ki**2 * integral


@dataclass(frozen=True)
class PluralLoss:
    """Bin masses on the input grid, shift probabilities and lost high-side mass."""

    spectrum: np.ndarray
    kernel: np.ndarray
    overflow: float


def plural_scattering(single, low_loss_pmf, mean_losses):
    """Condition on one core loss and add Poisson-distributed low-loss events.

    Both arrays are 1D bin masses with the same uniform spacing. Entry j of
    low_loss_pmf is the probability for an additional loss of j steps in one
    event. Remove the zero-loss peak before supplying this normalized PMF.
    mean_losses = t/λ_low counts these events only. No renormalization or
    wraparound. The returned overflow includes shifts exceeding the grid
    and shorter shifts that move some core intensity past its upper edge.
    """
    signal, p = map(_nonnegative, (single, low_loss_pmf))
    if (
        signal.ndim != 1
        or not signal.size
        or p.ndim != 1
        or p.size < 2
        or p[0] != 0
        or abs(p.sum() - 1) > 1e-13
    ):
        raise ValueError("expected 1D core signal and normalized positive-loss PMF")
    if not 0 <= mean_losses <= -np.log(np.finfo(float).tiny):
        raise ValueError("expected nonnegative mean with representable exp(-mean)")

    # K(z)=exp(mean*(P(z)-1)). Equate coefficients in K'=mean*P'*K.
    # Nonnegative shifts make the finite prefix exact at every order.
    kernel = np.zeros_like(signal)
    kernel[0] = np.exp(-mean_losses)
    shifts = np.flatnonzero(p[: signal.size])
    if mean_losses and shifts.size:
        coeff = mean_losses * shifts * p[shifts]
        for i in range(shifts[0], signal.size):
            count = shifts.searchsorted(i, side="right")
            kernel[i] = coeff[:count] @ kernel[i - shifts[:count]] / i
    spectrum = np.convolve(signal, np.trim_zeros(kernel, "b"))[: signal.size]
    overflow = max(0.0, signal.sum() - spectrum.sum())
    return PluralLoss(spectrum, kernel, float(overflow))
