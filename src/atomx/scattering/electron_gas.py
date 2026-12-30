"""Retarded on-shell G₀W₀ self-energy of the unpolarized 3D electron gas.

Zero temperature, free dispersion and a single undamped plasmon pole.
The q² term in Ω² uses the high-frequency, long-wave coefficient 3/5,
not the Thomas–Fermi coefficient 1/3. See docs/cu_k_solid/self_energy.md.
"""

from math import log, log1p, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def _exchange(p, kf):
    if p == kf:
        return -kf / pi
    return ((p - kf) * (p + kf) / (2 * p) * log1p(2 * kf / (p - kf)) - kf) / pi


def _pole_correlation(p, kf, wp2, *, q2_coefficient=0.6):
    """Dynamic retarded term for one unit-strength pole of squared energy wp2."""
    alpha = q2_coefficient * kf**2
    a, b = p - kf, p + kf
    excess = a * b / 2

    def omega(q):
        return sqrt(wp2 + q * q * (alpha + 0.25 * q * q))

    # With μ = cos(p,q), the free energy transfer pqμ−q²/2 is bounded
    # above by min(s,excess) for unoccupied final electron states.
    # Emission requires both s = pq−q²/2 > Ω and excess > Ω.
    # The first inequality holds between the two positive roots of
    # s²−Ω². The second imposes the Pauli cutoff qc.
    def recoil(q):
        return q * q * (p * p - alpha - p * q) - wp2

    peak = 2 * (p * p - alpha) / (3 * p)
    height = recoil(peak)
    bounds = [0.0, a, b, min(peak, a)]
    width = 0.0
    if height > 0 and excess**2 > wp2:
        lo = brentq(recoil, 0, peak, xtol=1e-15)
        hi = brentq(recoil, peak, p, xtol=1e-15)
        delta = excess**2 - wp2
        qc = sqrt(2 * delta / (sqrt(alpha**2 + delta) + alpha))
        hi = min(hi, qc)
        if hi - lo > 64 * np.spacing(max(a, hi)):
            bounds += [lo, hi]

            # Integral of 1/(q Ω) from lo to hi, using z=1/q².
            def argument(q):
                return alpha + 2 * (wp2 + sqrt(wp2) * omega(q)) / q**2

            width = sqrt(wp2) / (4 * p) * log(argument(lo) / argument(hi))

    def principal(q):
        w = omega(q)
        pq, kinetic = p * q, 0.5 * q * q
        denom = w + pq + kinetic
        # In a < q < b, both occupied and unoccupied angular arcs occur.
        if a < q < b:
            upper = excess
            span = excess + pq + kinetic
            hole = log1p(0.5 * (q - a) * (b - q) / (w + excess))
        else:
            upper = pq - kinetic
            span = 2 * pq
            hole = 0.0
        # Avoid cancellation of the two unoccupied logs at q→0 and q→∞.
        if span < 0.5 * denom:
            electron = log1p(-span / denom)
        elif peak / 2 < q < a:
            # Expand s²−Ω² about its maximum to retain the quadratic
            # distance at a double root (low-density emission threshold).
            d = height - (q - peak) ** 2 * p * (q + peak / 2)
            electron = log(abs(d) / ((w + upper) * denom))
        else:
            electron = log(abs(w - upper) / denom)
        return (electron + hole) / (q * w)

    pref = wp2 / (2 * pi * p)
    # Request an absolute error on the weighted integral for high-energy poles.
    atol = 1e-10 / max(1.0, pref)

    def endpoint_map(t, left, right):
        q = left + (right - left) * t * t * (3 - 2 * t)
        if q in (left, right):
            return 0.0
        return 6 * t * (1 - t) * (right - left) * principal(q)

    cuts = sorted(set(bounds))
    results = [
        quad(
            endpoint_map,
            0,
            1,
            args=(left, right),
            epsabs=atol,
            epsrel=1e-10,
            full_output=True,
            limit=400,
        )
        for left, right in zip(cuts, cuts[1:], strict=False)
    ]
    results.append(
        quad(principal, b, np.inf, epsabs=atol, epsrel=1e-10, full_output=True)
    )
    if (
        any(len(res) != 3 for res in results)
        or pref * sum(res[1] for res in results) > 1e-8
    ):
        raise ArithmeticError("electron-gas radial quadrature did not converge")
    return complex(pref * sum(res[0] for res in results), -width)


def _on_shell(p_au, kf_au, correlation):
    """Sum exchange once with the specified dynamic contribution."""
    p, kf = np.broadcast_arrays(p_au, kf_au)
    if (
        not p.size
        or p.dtype.kind not in "fiu"
        or kf.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or not np.isfinite(kf).all()
        or np.any(kf <= 0)
        or np.any(p < kf)
    ):
        raise ValueError("expected real finite momenta p ≥ kF > 0")
    result = np.empty(p.shape, dtype=complex)
    for index in np.ndindex(p.shape):
        momentum, fermi = float(p[index]), float(kf[index])
        dynamic = correlation(momentum, fermi)
        result[index] = complex(_exchange(momentum, fermi) + dynamic.real, dynamic.imag)
    if not np.isfinite(result).all() or np.any(result.imag > 0):
        raise ArithmeticError("invalid retarded self-energy")
    return result


def on_shell_self_energy(p_au, kf_au):
    """Return Σˣ + Σᶜᴿ in hartree for real momenta p ≥ kF > 0 in bohr⁻¹.

    Arguments broadcast to the returned complex128 array. Includes the
    absolute Fermi-surface value. No subtraction of an existing potential,
    core-hole broadening or quasiparticle renormalization is performed.
    """
    return _on_shell(
        p_au, kf_au, lambda p, kf: _pole_correlation(p, kf, 4 * kf**3 / (3 * pi))
    )
