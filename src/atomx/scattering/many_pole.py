"""Optical loss moments and a retarded many-pole G₀W₀ self-energy.

Kas et al., Phys. Rev. B 76, 195116 (2007), Eqs. (5)–(8). Default dispersion
uses 3/5 as in electron_gas. Thomas-Fermi uses 1/3 as in Kas et al. No normalization or
spectral completion is implicit. See docs/cu_k_solid/many_pole.md.
"""

from math import pi

import numpy as np

from atomx.scattering.electron_gas import _on_shell, _pole_correlation


def _vector(values):
    values = np.asarray(values)
    if (
        values.ndim != 1
        or not values.size
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("expected a finite, nonnegative real vector")
    return values.astype(float, copy=False)


def _moments(x, loss):
    """Integrate L/ω and ωL on each interval for a piecewise linear L."""
    a, b = x[:-1], x[1:]
    left, right = loss[:-1], loss[1:]
    first = (b - a) * ((2 * a + b) * left + (a + 2 * b) * right) / 6
    # At a = 0 we require L(0)=0, so the inverse moment is simply L(b).
    inverse = right.copy()
    pos = a > 0
    t = (b[pos] - a[pos]) / a[pos]
    log = np.log1p(t)
    # Coefficient of L(b), 1 - log(1+t)/t. Use its series for short cells.
    c = 1 - log / t
    small = t < 1e-4
    z = t[small]
    c[small] = z * (1 / 2 - z * (1 / 3 - z * (1 / 4 - z / 5)))
    inverse[pos] = left[pos] * (log - c) + right[pos] * c
    return inverse, first


def loss_poles(energy_Ha, loss, bins=32):
    """Match two moments of the optical ELF L=−Im(1/ε) on its supplied window.

    Return (omega_Ha, strengths), 1D arrays of positive pole energies and
    dimensionless static weights g. The spectrum is linear between samples.
    Use equal log-energy bins between the first and last positive samples,
    extending the first bin to the origin if a zero-energy sample is present.
    Exactly empty bins are omitted. No Drude or high-energy tail is added.
    """
    x, y = _vector(energy_Ha), _vector(loss)
    if x.shape != y.shape or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("expected aligned arrays on strictly increasing energies")
    if x[0] == 0 and y[0] != 0:
        raise ValueError("L(0) must vanish for the inverse moment to exist")
    if not np.any(y):
        raise ValueError("the optical loss is identically zero")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    lo = x[0] if x[0] else x[1]
    if lo == x[-1]:
        edges = np.linspace(0, x[-1], bins + 1)
    else:
        edges = np.geomspace(lo, x[-1], bins + 1)
        edges[0] = x[0]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("energy bins are not resolved")
    grid = np.union1d(x, edges)
    idx = np.searchsorted(grid, edges[:-1])
    inv, f = _moments(grid, np.interp(grid, x, y))
    g = (2 / pi) * np.add.reduceat(inv, idx)
    first = (2 / pi) * np.add.reduceat(f, idx)
    active = g > 0
    omega = np.sqrt(first[active] / g[active])
    if not np.isfinite(omega).all() or np.any(omega <= 0) or not np.isfinite(g).all():
        raise ArithmeticError("invalid pole moments")
    return omega, g[active]


def many_pole_self_energy(
    p_au, kf_au, omega_Ha, strengths, *, dispersion="high_frequency"
):
    """Return absolute retarded Σˣ+Σᶜ in hartree for p ≥ kF > 0 in bohr⁻¹.

    Momenta broadcast, and each element uses the same optical spectrum.
    Each pole contributes g_i times its dynamic term. Exchange enters once
    even if sum(g) differs from unity. No Fermi offset is subtracted.
    For Ω²=ω²+c kF² q²+q⁴/4, high_frequency uses c=3/5 and
    thomas_fermi uses c=1/3. This choice changes both parts of Σ.
    """
    if dispersion == "high_frequency":
        coefficient = 3 / 5
    elif dispersion == "thomas_fermi":
        coefficient = 1 / 3
    else:
        raise ValueError("unknown finite-q dispersion")
    omega, g = _vector(omega_Ha), _vector(strengths)
    if omega.shape != g.shape or np.any(omega <= 0):
        raise ValueError("each positive pole energy needs one static weight")
    poles = [
        (float(w) ** 2, float(weight))
        for w, weight in zip(omega, g, strict=True)
        if weight
    ]

    def correlation(p, kf):
        return sum(
            weight * _pole_correlation(p, kf, w2, q2_coefficient=coefficient)
            for w2, weight in poles
        )

    return _on_shell(p_au, kf_au, correlation)
