"""He-like point-nucleus 1s² screened self-energy in Feynman gauge.

Only two disjoint pieces of Eq. (3) of arXiv:physics/9707009. Free internal
propagators, with the reducible term in the same UV scheme, and the double
reference pole of the bound propagators. Neither is the screened energy.
See vertex_green for the regular remainder. No perturbed-orbital diagram.
All loop momenta are in units m=c=hbar=1. Results use CODATA alpha.
"""

from math import atan, cos, gamma, log, pi, sin, sqrt
from numbers import Integral

import numpy as np
from numba import njit
from scipy.special import roots_legendre

from atomx.constants import ALPHA, HARTREE_EV


@njit(cache=True)
def _hankel(s, t):
    """Normalized averages of j0 and j1 over r**s exp(-r), s>1."""
    if t < 0.001:
        a = (s + 1) * (s + 2) * t * t
        b = (s + 3) * (s + 4) * t * t
        c = (s + 2) * (s + 3) * t * t
        d = (s + 4) * (s + 5) * t * t
        return 1 - a / 6 + a * b / 120, (s + 1) * t * (1 - c / 10 + c * d / 280) / 3
    theta = atan(t)
    r = sqrt(1 + t * t)
    norm = r ** (-s) / (s * t)
    return norm * sin(s * theta), norm * (
        r * sin((s - 1) * theta) / ((s - 1) * t) - cos(s * theta)
    )


@njit(cache=True)
def _spinor(k, e, zeta, norm):
    # Upper A and lower B sigma.p in a unitary Fourier convention.
    j0, j1 = _hankel(1 + e, k / zeta)
    return norm * j0, norm * zeta * j1 / ((1 + e) * k)


@njit(cache=True)
def _integrand(t, v, q, e, a, b, c, d, x, y):
    """Singlet contraction of the numerator after shifting loop momentum.

    q along z, p=(t,0,v), p'=(t,0,v+q). Unprimed spinor (a,b sigma.p),
    primed (c,d sigma.p'). Return charge and current including spatial
    metric and spectator spin trace, before radial spectator factors.
    """
    u = v + q
    energy = (1 - x) * e
    rx = (1 - x) * t
    rz = v - x * (v + y * q)
    lz = rz + q
    # Components of bar(u') slash(R) and slash(L) u in the Pauli basis.
    s1 = c * energy - d * (t * rx + u * rz)
    s2 = a * energy - b * (t * rx + v * lz)
    h1 = -d * (u * rx - t * rz)
    h2 = -b * (lz * t - rx * v)
    x1, z1 = d * energy * t - c * rx, d * energy * u - c * rz
    x2, z2 = a * rx - b * energy * t, a * lz - b * energy * v
    dot = t * t + v * u
    scalar = s1 * s2 - h1 * h2 - x1 * x2 - z1 * z2 - 4 * energy * (c * a - d * b * dot)
    magnetic = -2 * (s1 * z2 + z1 * s2) + 4 * rx * d * b * t * q
    return scalar, magnetic


@njit(cache=True)
def _matrix(t, v, q, e, a, b, c, d, xx, wx, yy, wy):
    u = v + q
    bare_c = c * a + d * b * (t * t + u * v)
    bare_m = 2 * (d * a * u - c * b * v)
    # Eq. (A7) of physics/0312151. x*log(x) and the d-dimensional
    # numerator term integrated exactly, common to all four components.
    common = -1.5
    electric = 0.0
    magnetic = 0.0
    rho = 1 - e * e + t * t + v * v
    for j in range(len(yy)):
        y = yy[j]
        left = rho + y * q * (u + v)
        right = 1 + y * (1 - y) * q * q
        for i in range(len(xx)):
            x = xx[i]
            den = (1 - x) * left + x * right
            w = 2 * wx[i] * wy[j]
            common += w * (1 / den - x * log(den))
            ec, mc = _integrand(t, v, q, e, a, b, c, d, x, y)
            electric += w * ec / den
            magnetic += w * mc / den
    return bare_c, bare_m, common * bare_c + electric, common * bare_m + magnetic


@njit(cache=True)
def _loop(e, zeta, norm, grid, angles, x_grid, y_grid):
    s, ws = grid
    cosines, wc = angles
    xx, wx = x_grid
    yy, wy = y_grid
    total = np.zeros(4)
    for i in range(len(s)):
        p = zeta * s[i] / (1 - s[i])
        dp = zeta * ws[i] / (1 - s[i]) ** 2
        a, b = _spinor(p, e, zeta, norm)
        # p' >= p by Hermiticity. Split q at 2p so the angular domain is
        # smooth on each segment, including the forward Coulomb pole.
        for region in (0, 1):
            for j in range(len(s)):
                if region == 0:
                    q = 2 * p * s[j]
                    dq = 2 * p * ws[j]
                    length = 1 + s[j]
                else:
                    q = 2 * p + zeta * s[j] / (1 - s[j])
                    dq = zeta * ws[j] / (1 - s[j]) ** 2
                    length = 2.0
                f0, f1 = _hankel(2 * e, q / (2 * zeta))
                for k in range(len(cosines)):
                    ct = 1 - length * cosines[k]
                    t, v = p * sqrt((1 - ct) * (1 + ct)), p * ct
                    pp = sqrt(t * t + (v + q) ** 2)
                    c, d = _spinor(pp, e, zeta, norm)
                    bc, bm, vc, vm = _matrix(t, v, q, e, a, b, c, d, xx, wx, yy, wy)
                    factor = 2 / pi * dp * p * p * dq * wc[k] * length
                    total[0] += factor * bc * f0
                    total[1] += factor * bm * zeta * f1
                    total[2] += factor * vc * f0
                    total[3] += factor * vm * zeta * f1
    return total


def _unit(n, graded=False):
    nodes, w = roots_legendre(n)
    if graded:
        return np.sin(pi * (1 + nodes) / 4) ** 2, pi * np.cos(pi * nodes / 2) * w / 4
    return (1 + nodes) / 2, w / 2


def screened_vertex_1s2(z, order=32):
    """Compute partial vertex + reducible terms, point nucleus only.

    Use Z=20..100. The pair of components is (Coulomb, magnetic).
    The finite free vertex and free derivative separately depend on the
    UV convention. Do not add these data to a tabulated screened SE.
    """
    if not isinstance(z, Integral) or not 20 <= z <= 100:
        raise ValueError("expected integral 20 <= Z <= 100")
    if not isinstance(order, Integral) or not 12 <= order <= 80:
        raise ValueError("expected integral 12 <= order <= 80")
    zeta = ALPHA * int(z)
    e = sqrt(1 - zeta * zeta)
    norm = (
        sqrt((1 + e) / pi * (2 * zeta) ** (2 * e + 1) / gamma(2 * e + 1))
        * gamma(e + 2)
        / zeta ** (e + 2)
    )
    grid = _unit(order)
    angles = _unit(order // 2, True)
    quad = _unit(order // 2, True)
    raw = _loop(e, zeta, norm, grid, angles, quad, quad)
    s, w = _unit(4 * order)
    p = zeta * s / (1 - s)
    weight = zeta * w / (1 - s) ** 2
    f0, f1 = np.array([_hankel(2 * e, k / (2 * zeta)) for k in p]).T
    # Tree graph evaluated independently with both currents transformed.
    tree = 2 / pi * np.array([weight @ (f0**2), 2 * zeta**2 * (weight @ (f1**2))])
    # Two internal reference propagators. Only the magnetic commutator
    # survives; its static photon kernel is subtracted before the Wick
    # integral. A spin triplet replaces the external singlet between them.
    pole = -16 / (3 * pi) * tree[1] * zeta**2 * (weight @ (f1**2 / p))
    a, b = np.array([_spinor(k, e, zeta, norm) for k in p]).T
    metric = weight * p**2
    density = a * a + p**2 * b * b
    # Forward temporal vertex from -dSigma_R/dE in a separate integral.
    x, wx = _unit(4 * order, True)
    d = 1 - (1 - x) * (e * e - p[:, None] ** 2)
    slash = e * density - 2 * a * b * p * p
    mass = a * a - p * p * b * b
    derivative = density * (2 * (1 - x) * (1 + np.log(x * d)) @ wx) + (4 * e) * (
        2 * mass * ((1 - x) / d @ wx) - slash * ((1 - x) ** 2 / d @ wx)
    )
    red = float(metric @ derivative)
    unit = HARTREE_EV / (2 * pi)
    return dict(
        z=int(z),
        order=int(order),
        energy_mc2=e,
        norm=metric @ density,
        tree_eV=(tree * HARTREE_EV / ALPHA).tolist(),
        tree_cross_eV=(raw[:2] * HARTREE_EV / ALPHA).tolist(),
        free_vertex_eV=(unit * raw[2:]).tolist(),
        free_reducible_eV=(unit * tree * red).tolist(),
        free_sum_eV=unit * (raw[2:] + tree * red).sum(),
        double_pole_eV=HARTREE_EV * pole,
    )
