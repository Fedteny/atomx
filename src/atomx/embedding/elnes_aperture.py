"""Coaxial incoherent illumination and measured low-loss convolution for EELS."""

import numpy as np

from atomx.constants import ALPHA_SQ, HARTREE_EV
from atomx.embedding.elnes_transport import _nonnegative, annular_sticks


def _overlap(theta, a, b):
    """Area of two spherical caps separated by theta / incident cap area.

    Use half-angle identities throughout. The intersection is two cap
    sectors less twice the spherical triangle with sides a,b,theta.
    """
    area = 4 * np.pi * np.sin(a / 2) ** 2
    small = 4 * np.pi * np.sin(min(a, b) / 2) ** 2
    out = np.where(theta <= abs(a - b), small / area, 0.0)
    partial = (theta > abs(a - b)) & (theta < a + b)
    t = theta[partial]

    def angle(u, v):
        sine_sq = (
            np.sin((v + u - t) / 2) * np.sin((v - u + t) / 2) / (np.sin(u) * np.sin(t))
        )
        return 2 * np.arcsin(np.sqrt(sine_sq.clip(0, 1)))

    h = (a + b + t) / 2
    excess = 4 * np.arctan(
        np.sqrt(
            np.maximum(
                0,
                np.tan(h / 2)
                * np.tan((h - a) / 2)
                * np.tan((h - b) / 2)
                * np.tan((h - t) / 2),
            )
        )
    )
    out[partial] = (
        4 * angle(a, b) * np.sin(a / 2) ** 2
        + 4 * angle(b, a) * np.sin(b / 2) ** 2
        - 2 * excess
    ) / area
    return out.clip(0, 1)


def convergent_sticks(
    loss_eV,
    q_bohr_inv,
    structure,
    *,
    beam_eV,
    convergence_mrad,
    collection_mrad,
    order=48,
):
    """Relative scalar Born integral for a uniform incoherent incident cap.

    Same isotropic S[q,stick] and phase space as annular_sticks. Average
    over incident solid angle, integrate over outgoing solid angle. No
    beam diffraction, coherent probe interference or specimen texture.
    Both apertures are centered on the optical axis. Order is Gauss
    quadrature order per log(q²) segment. No extrapolation.
    """
    if (
        not 0 <= convergence_mrad < 500 * np.pi
        or not 0 < collection_mrad < 500 * np.pi
        or not isinstance(order, int)
        or not 2 <= order <= 256
    ):
        raise ValueError("invalid semi-angle or quadrature order")
    # Check all inputs and tabulated support, including the largest angle.
    disk = annular_sticks(
        loss_eV,
        q_bohr_inv,
        structure,
        beam_eV=beam_eV,
        inner_mrad=0,
        outer_mrad=convergence_mrad + collection_mrad,
    )
    if convergence_mrad == 0:
        return disk
    loss, q, s = map(_nonnegative, (loss_eV, q_bohr_inv, structure))
    a, b = convergence_mrad / 1000, collection_mrad / 1000
    ti = beam_eV / HARTREE_EV
    tf = ti - loss / HARTREE_EV
    ki = np.sqrt(ti * (2 + ALPHA_SQ * ti))
    kf = np.sqrt(tf * (2 + ALPHA_SQ * tf))
    dk = loss / HARTREE_EV * (2 + ALPHA_SQ * (ti + tf)) / (ki + kf)
    lo = dk**2
    split = lo + 4 * ki * kf * np.sin((a - b) / 2) ** 2
    hi = lo + 4 * ki * kf * np.sin((a + b) / 2) ** 2
    x = q * q
    y = s / x[:, None]
    nodes, w = np.polynomial.legendre.leggauss(order)
    result = np.zeros_like(loss)
    for j, (left, right) in enumerate(zip(x[:-1], x[1:], strict=True)):
        for lower, upper in ((lo, split), (split, hi)):
            l = lower.clip(left, right)
            h = upper.clip(left, right)
            if not (h > l).any():
                continue
            half = np.log(h / l) / 2
            q2 = l * np.exp((nodes[:, None] + 1) * half)
            theta = 2 * np.arcsin(np.sqrt(((q2 - lo) / (4 * ki * kf)).clip(0, 1)))
            values = y[j] + (y[j + 1] - y[j]) * (q2 - left) / (right - left)
            result += half * (w @ (_overlap(theta, a, b) * values))
    return np.pi / ki**2 * result


def measured_low_loss(single, kernel, *, zero_index):
    """One linear convolution, retaining the input grid and both lost tails.

    Supply bin masses on the same uniform spacing. Kernel includes the
    measured zero-loss response and plural events. Normalize once. Do not
    combine this with a Poisson expansion or another instrumental kernel.
    """
    x, p = map(_nonnegative, (single, kernel))
    if (
        x.ndim != 1
        or not x.size
        or p.ndim != 1
        or not p.sum() > 0
        or not isinstance(zero_index, (int, np.integer))
        or not 0 <= zero_index < p.size
    ):
        raise ValueError("invalid bin masses or zero index")
    full = np.convolve(x, p / p.sum())
    stop = zero_index + len(x)
    return full[zero_index:stop], full[:zero_index].sum(), full[stop:].sum()


def powder_strength(vertices, wave):
    """Exact directional mean of the squared scalar filled-p-shell vertex.

    vertices[q,1,3,r,lm] are partial_wave_vertices for any single axis.
    wave[band,r,lm] are complex ket coefficients in complete l blocks.
    Summing the three core components leaves an operator transforming
    under rotations only on the final space. Its SO(3) average vanishes
    between inequivalent l blocks and is the magnetic trace/(2l+1)
    within each block, including all radial off-diagonal elements.
    This reduction is invalid for oriented samples or selected core m.
    """
    v, w = map(np.asarray, (vertices, wave))
    if (
        v.ndim != 5
        or v.shape[1:3] != (1, 3)
        or w.ndim != 3
        or v.shape[-2:] != w.shape[-2:]
        or not w.size
        or not np.isfinite(v).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("expected finite single-axis vertices and matching bands")
    levels = int(np.sqrt(w.shape[-1]))
    if levels**2 != w.shape[-1]:
        raise ValueError("incomplete l block")
    result = np.zeros((len(v), len(w)))
    for ell in range(levels):
        block = slice(ell**2, (ell + 1) ** 2)
        m = 2 * ell + 1
        left = v[:, 0, :, :, block].swapaxes(-1, -2).reshape(-1, w.shape[1])
        right = w[:, :, block].swapaxes(-1, -2).reshape(-1, w.shape[1])
        amp = (left @ right.T).reshape(len(v), 3 * m, len(w), m)
        result += (np.abs(amp) ** 2).sum(axis=(1, 3)) / m
    return result
