"""Zero-temperature intrinsic satellites acting on a signed EXAFS modulation.

Independent bosons, a sudden stationary point hole and a flat atomic
background above threshold. This model omits interference with the escaping
electron. The input already sets the relaxed energy zero and all extrinsic
losses. See docs/spectra_tier2/satellites/ for the scope and checks.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
from scipy.special import gammainc, roots_legendre

from atomx.constants import BOHR_RADIUS_M, HARTREE_EV
from atomx.scattering.many_pole import _vector

EV_A2 = 0.5 * HARTREE_EV * (BOHR_RADIUS_M * 1e10) ** 2
MAX_BINS = 65536


@dataclass(frozen=True)
class HoleLoss:
    """Loss PMF prefix. overflow includes the unrepresented Poisson tail."""

    step_eV: float
    intensity: np.ndarray
    probability: np.ndarray
    mean_count: float
    mean_eV: float
    overflow: float
    orders: int
    order_tail: float


def _positive(x):
    a = np.asarray(x)
    return a.ndim == 0 and a.dtype.kind in "iuf" and np.isfinite(a) and a > 0


def compound_prefix(intensity, mean_count):
    """Compound Poisson PMF with nonnegative increments and a known total rate.

    intensity[j] is the expected number of events of energy j steps.
    mean_count includes events beyond the grid. Return the in-window PMF,
    highest included order and bound on in-window mass omitted by the order cut.
    """
    a = _vector(intensity)
    if (
        len(a) > MAX_BINS
        or a[0] != 0
        or np.asarray(mean_count).ndim != 0
        or np.asarray(mean_count).dtype.kind not in "iuf"
        or not 0 <= mean_count <= 32
        or a.sum() > mean_count + 1e-12
    ):
        raise ValueError("require resolved positive loss bins and total rate in [0,32]")
    # A convolution at every order is linear, padded by scipy to at least
    # 2*n-1. Any mass above the retained prefix can never return.
    pmf = np.zeros_like(a)
    pmf[0] = np.exp(-float(mean_count))
    term = pmf.copy()
    order = 0
    active = np.flatnonzero(a)
    while (tail := float(gammainc(order + 1, mean_count))) > 1e-14:
        if not active.size or (order + 1) * int(active[0]) >= len(a):
            tail = 0.0
            break
        order += 1
        start = order * int(active[0])
        term = fftconvolve(term, a)[: len(a)] / order
        if np.min(term) < -1e-13:
            raise ArithmeticError("negative Poisson order")
        # Suppress FFT roundoff on the analytically forbidden support.
        term[:start] = 0
        np.maximum(term, 0, out=term)
        pmf += term
    if not np.isfinite(pmf).all() or pmf.sum() > 1 + 1e-11:
        raise ArithmeticError("invalid compound probability")
    return pmf, order, tail


def point_hole_loss(kf_au, omega_Ha, strengths, *, step_eV, stop_eV):
    """Discretize a Thomas-Fermi many-pole point-hole spectrum.

    For Ω²=ω²+kF² q²/3+q⁴/4 each rate is gω² dq/(π Ω³), in atomic
    units. The kernel uses nearest energy bins, including all orders
    within a Poisson tail of 1e-14. No shift, renormalization of the
    optical poles or broadening of the zero-loss line is applied.
    """
    w, g = map(_vector, (omega_Ha, strengths))
    if (
        not all(_positive(x) for x in (kf_au, step_eV, stop_eV))
        or w.shape != g.shape
        or np.min(w) * HARTREE_EV <= 0.5 * step_eV
        or stop_eV / step_eV >= MAX_BINS
    ):
        raise ValueError("invalid kF, poles or unresolved loss grid")
    alpha = float(kf_au) ** 2 / 3
    n = int(stop_eV / step_eV) + 1
    # Integrate each peak on its own natural momentum scale. Independent
    # from in-window quadrature, this includes events beyond stop_eV.
    scale = w * np.sqrt(2 / (np.hypot(alpha, w) + alpha))

    def moments(u):
        q = u * scale
        energy2 = w * w + q * q * (alpha + 0.25 * q * q)
        rate = g * w * w * scale / (np.pi * energy2)
        return np.array([np.sum(rate / np.sqrt(energy2)), np.sum(rate)])

    (mean, moment), err = quad_vec(moments, 0, np.inf, epsabs=1e-13, epsrel=1e-12)
    analytic = (g * w / (2 * np.sqrt(w + alpha))).sum()
    if not np.isfinite(err) or err > 1e-10 or abs(moment - analytic) > 1e-10:
        raise ArithmeticError("point-hole moment check failed")
    rates = np.zeros(n)
    edges = (np.arange(n) + 0.5) * step_eV / HARTREE_EV
    nodes, weights = roots_legendre(10)
    for wi, gi in zip(w, g, strict=True):
        # Change variables back to q at every bin edge to remove the
        # integrable square-root singularity at a pole's onset.
        first = int(edges.searchsorted(wi, side="right"))
        if first == n or gi == 0:
            continue
        diff = np.maximum(edges[first - 1 :] ** 2 - wi * wi, 0)
        q = np.sqrt(2 * diff / (np.sqrt(alpha**2 + diff) + alpha))
        radius = 0.5 * np.diff(q)
        middle = q[:-1] + radius
        for node, weight in zip(nodes, weights, strict=True):
            q2 = (middle + node * radius) ** 2
            rates[first:] += (
                (weight * gi * wi * wi / np.pi)
                * radius
                / (wi * wi + q2 * (alpha + 0.25 * q2)) ** 1.5
            )
    pmf, orders, tail = compound_prefix(rates, mean)
    rates.setflags(write=False)
    pmf.setflags(write=False)
    return HoleLoss(
        float(step_eV),
        rates,
        pmf,
        float(mean),
        float(analytic * HARTREE_EV),
        max(0.0, float(1 - pmf.sum())),
        orders,
        tail,
    )


def conditional_map(k_Ainv, targets_Ainv, probability, *, step_eV):
    """Build a map from χ(k) samples to threshold-conditioned values at targets.

    Use E=ℏ²k²/(2m) above the edge. A constant unmodulated absorption
    background cancels against the available probability at each energy.
    Return (linear operator, available probability). Only the probability
    must be nonnegative. Apply the operator to unweighted signed χ.
    """
    k, out, p = map(_vector, (k_Ainv, targets_Ainv, probability))
    if (
        not _positive(step_eV)
        or k.size < 4
        or k[0] != 0
        or np.any(np.diff(k) <= 0)
        or out.max() > k[-1]
        or p[0] <= 0
        or p.sum() > 1 + 1e-11
        or len(p) > MAX_BINS
        or k.size > 2048
        or out.size * k.size > 4_000_000
    ):
        raise ValueError("incompatible k mesh, loss prefix or map budget")
    energies = EV_A2 * out**2
    if energies.max() >= len(p) * step_eV:
        raise ValueError("loss prefix does not cover all target energies")
    losses = np.arange(len(p)) * step_eV
    # Accumulate four weighted moments per k interval, shared for all input
    # spectra. No [target,loss,input] interpolation tensor is materialized.
    coeff = CubicSpline(k, np.eye(len(k)), axis=0, extrapolate=False).c
    matrix = np.empty((len(out), len(k)))
    available = np.empty(len(out))
    for i, energy in enumerate(energies):
        n = losses.searchsorted(energy, side="right")
        available[i] = p[:n].sum()
        shifted = np.sqrt((energy - losses[:n]) / EV_A2)
        shifted[0] = out[i]
        j = np.minimum(k.searchsorted(shifted, side="right"), len(k) - 1) - 1
        dx = shifted - k[j]
        vals = p[:n] / available[i]
        moments = np.empty((4, len(k) - 1))
        for row in moments[::-1]:
            row[:] = np.bincount(j, weights=vals, minlength=len(k) - 1)
            vals = vals * dx
        matrix[i] = np.einsum("ab,abc->c", moments, coeff)
    if not np.isfinite(matrix).all() or np.max(abs(matrix.sum(axis=1) - 1)) > 1e-10:
        raise ArithmeticError("loss conditioning failed to preserve constants")
    return matrix, available
