"""Perturbed-orbital diagram of the point-Coulomb 1s² screened self-energy.

Natural units m_e=c=hbar=1. Feynman gauge, exchange at zero transfer and
the same covariant UV prescription as screened_vertex. No finite nuclear
size or excited states. Finite angular windows, infinite Wick contour without fitted tails.
"""

from math import gamma, pi, sqrt
from numbers import Integral

import numpy as np
from numba import njit
from scipy.fft import fht
from scipy.interpolate import CubicSpline
from scipy.special import gammainc, gammaincc, roots_jacobi

from atomx.constants import ALPHA, HARTREE_EV
from atomx.properties.transitions import screened_vertex as uv
from atomx.properties.transitions import vertex_green as vg


def _spin(zeta):
    e = sqrt(1 - zeta * zeta)
    return np.array([sqrt((1 + e) / 2), zeta / sqrt(2 * (1 + e))])


def _variation(g, dr, scalar, magnetic, r, zeta):
    """Solve (E-H) xi=(W-<W>) a in the rotating basis [a,J a].

    The two terms of W are scalar*identity and 2*magnetic*sigma_x
    after spin-singlet projection. The reference state a is normalized.
    """
    e = sqrt(1 - zeta * zeta)
    rho = g * g
    unit = np.ones_like(r)
    rhs = scalar + 2 * zeta * magnetic
    rhs = rhs - dr @ (rho * rhs) / (dr @ rho)
    # The integrating factor is g². Integrate inward beyond the peak
    # so numerical loss of orthogonality cannot excite a growing mode.
    source = dr * rho * rhs
    b = (
        np.where(
            r * zeta < 1,
            -_accumulate(source, unit),
            _accumulate(source[::-1], unit)[::-1],
        )
        / rho
    )
    a = _accumulate(dr * (2 * e * magnetic - 2 * (e + zeta / r) * b), unit)
    a -= dr @ (rho * a) / (dr @ rho)
    spin = _spin(zeta)
    return np.outer(a, spin) + np.outer(b, [-spin[1], spin[0]])


def _fields(zeta, e, r, x):
    vc = gammainc(2 * e + 1, x) / r + zeta / e * gammaincc(2 * e, x)
    vb = (
        zeta
        / 3
        * (
            (2 * e + 1) * gammainc(2 * e + 2, x) / (r * x)
            + 2 * zeta * x * gammaincc(2 * e - 1, x) / (2 * e * (2 * e - 1))
        )
    )
    return vc, vb


def _state(zeta, points):
    """Resolve the radial perturbation before applying the loop operator."""
    e = sqrt(1 - zeta * zeta)
    # Uniform log grid, far beyond the loop domain to control wrap around
    # on the logarithmic Hankel transform and both variation endpoints.
    t, h = np.linspace(-32, np.log(96), points, retstep=True)
    r = np.exp(t) / zeta
    x = 2 * zeta * r
    dr = h * r
    g = x**e * np.exp(-x / 2) * sqrt(2 * zeta / gamma(2 * e + 1))
    vc, vb = _fields(zeta, e, r, x)
    delta = _variation(g, dr, vc, vb, r, zeta)
    return r, g, delta


def _fourier(r, g, delta, bias=0.0):
    """Unitary spherical Fourier transform. Output (A,B) for (A,B sigma.p)."""
    h = np.log(r[-1] / r[0]) / (len(r) - 1)
    p = 1 / r[::-1]
    # The first momentum on the reciprocal mesh is too large. Pad
    # only the exponentially small large-r tail with exact zeros.
    m = len(r) // 2
    k = np.exp(-np.arange(m, 0, -1) * h) * p[0]
    p = np.r_[k, p]
    out = []
    for ell, d in enumerate(delta.T):
        a = np.pad(d * g * np.sqrt(r), (0, m))
        out.append(fht(a, h, mu=ell + 0.5, bias=bias) / p ** (ell + 1.5))
    return CubicSpline(np.log(p), np.array(out).T, extrapolate=False)


def _sigma(rho):
    """Mass-subtracted scalar and slash coefficients in units alpha/4pi."""
    u = 1 - rho
    t = np.log(rho)
    small = abs(u) < 1e-4
    ratio = np.where(
        small, -1 - u * (0.5 + u * (1 / 3 + u / 4)), t / np.where(small, 1, u)
    )
    b = np.where(
        small,
        0.5 + u * (1 / 6 + u * (1 / 12 + u / 20)),
        (1 + rho * ratio) / np.where(small, 1, u),
    )
    return 2 * (1 + 2 * rho * ratio), -(2 - rho) * b


@njit(cache=True)
def _moments(r, s):
    """Integrals of x^n / ((1-x) r + x s), 0 <= n <= 2."""
    v = s - r
    if abs(v) < 0.05 * r:
        a = b = c = 0.0
        for i in range(13, -1, -1):
            a = 1 / (i + 1) - (v / r) * a
            b = 1 / (i + 2) - (v / r) * b
            c = 1 / (i + 3) - (v / r) * c
        return a / r, b / r, c / r
    a = np.log(s / r) / v
    b = (1 - r * a) / v
    c = (0.5 - r * b) / v
    return a, b, c


@njit(cache=True)
def _coulomb(t, v, q, e, a, b, c, d, yy, wy):
    """Time component of screened_vertex._matrix, x integrated exactly."""
    u = v + q
    bare = c * a + d * b * (t * t + u * v)
    solution = -1.5 * bare
    k = 1 - e * e + t * t
    for j in range(len(yy)):
        y = yy[j]
        r = k + (1 - y) * v * v + y * u * u
        s = 1 + y * (1 - y) * q * q
        i0, i1, i2 = _moments(r, s)
        # Quadratic in x. Compute coefficients in the Lagrange basis.
        n0 = uv._integrand(t, v, q, e, a, b, c, d, 0.0, y)[0]
        n1 = uv._integrand(t, v, q, e, a, b, c, d, 0.5, y)[0]
        n2 = uv._integrand(t, v, q, e, a, b, c, d, 1.0, y)[0]
        common = 2 * i0 - np.log(s) + (s - r) * i2
        part = n0 * (i0 - 3 * i1 + 2 * i2) + 4 * n1 * (i1 - i2) + n2 * (2 * i2 - i1)
        solution += wy[j] * (bare * common + 2 * part)
    return bare, solution


@njit(cache=True)
def _one(zeta, e, pnodes, ratio, angle, quad, spin, delta, other, change):
    """Symmetrize the Coulomb singularity with p >= p' and log transfer."""
    ps, wp = pnodes
    xs, wx = ratio
    ys, wy = angle
    total = np.zeros((2, 2))
    for i, p in enumerate(ps):
        a, b = spin[i]
        da, db = delta[i]
        for j, x in enumerate(xs):
            h = p * x
            c, d = other[i, j]
            dc, dd = change[i, j]
            width = np.log((1 + x) / (1 - x))
            # p and p' interchangeable below. v is the component of p'
            # along q, with |p'+q|=p.
            for k, y in enumerate(ys):
                q = p * (1 - x) * np.exp(y * width)
                v = (p * p - h * h - q * q) / (2 * q)
                t = np.sqrt(max(0.0, h * h - v * v))
                factor = -zeta / pi * wp[i] * p**3 * wx[j] * x * width * wy[k]
                # Both placements of the external leg.
                for leg in range(3):
                    if leg == 0:
                        u, m, n, o = c, d, a, b
                    elif leg == 1:
                        u, m, n, o = c, d, da, db
                    else:
                        u, m, n, o = dc, dd, a, b
                    bare, loop = _coulomb(t, v, q, e, u, m, n, o, quad[0], quad[1])
                    idx = 0 if leg == 0 else 1
                    w = factor * (2 if leg == 0 else 1)
                    total[idx, 0] += w * bare
                    total[idx, 1] += w * loop
    return total


def _normalization(zeta, e):
    return (
        sqrt((1 + e) / pi * (2 * zeta) ** (2 * e + 1) / gamma(2 * e + 1))
        * gamma(e + 2)
        / zeta ** (e + 2)
    )


def _momentum(zeta, order, radial):
    r, g, delta = radial
    e = sqrt(1 - zeta * zeta)
    fourier = _fourier(r, g, delta)
    norm = _normalization(zeta, e)

    def spin(p):
        return np.array([uv._spinor(q, e, zeta, norm) for q in p.ravel()]).reshape(
            (*p.shape, 2)
        )

    s, ws = uv._unit(3 * order)
    p = zeta * s / (1 - s) ** 2
    dp = ws * zeta * (1 + s) / (1 - s) ** 3
    m, v = _sigma(zeta * zeta + p * p)
    a, b = spin(p).T
    values = []
    for c, d in (spin(p).T, fourier(np.log(p)).T):
        rho = a * c + b * d * p * p
        mass = a * c - b * d * p * p
        slash = e * rho - (a * d + b * c) * p * p
        values.append(
            [dp @ (p * p * col) for col in (rho, slash - mass, m * mass + v * slash)]
        )
    result = np.array(values)
    s, ws = uv._unit(order)
    p = zeta * s / (1 - s) ** 2
    dp = ws * zeta * (1 + s) / (1 - s) ** 3
    x = 1 - s**3
    h = p[:, None] * x
    one = _one(
        zeta,
        e,
        (p, dp),
        (x, 3 * s**2 * ws),
        uv._unit(order // 2, True),
        uv._unit(order // 2, True),
        spin(p),
        fourier(np.log(p)),
        spin(h),
        fourier(np.log(h)),
    )
    # Column 0 is the ordinary diagonal, 1 the response with external
    # factor alpha removed. Both in units of alpha*m_e.
    return (
        result[:, 0],
        result[:, 1] - one[:, 0],
        result[:, 2] / (4 * pi),
        one[:, 1] / (4 * pi),
    )


@njit(cache=True)
def _accumulate(values, ratio):
    """Tenth-order ordered radial integral with normalized leg ratios.

    Integrate the Lagrange interpolant on each mapped cell. Ratios
    convert each sample to the normalization at the cell's right edge.
    Both edges outside the useful integration region use trapezoids.
    """
    n = len(values)
    out = np.zeros_like(values)
    weights = (
        2067169 / 3628800,
        -40111 / 453600,
        581 / 25920,
        -28939 / 7257600,
        2497 / 7257600,
    )
    for i in range(1, n):
        u = ratio[i]
        v = 1.0
        pair = u * values[i - 1] + values[i]
        if i < 5 or i + 4 >= n:
            step = 0.5 * pair
        else:
            step = weights[0] * pair
            for j in range(1, 5):
                u *= ratio[i - j]
                v *= ratio[i + j]
                step += weights[j] * (u * values[i - 1 - j] + values[i + j] / v)
        out[i] = ratio[i] * out[i - 1] + step
    return out


@njit(cache=True)
def _born(pair, vdr):
    """Ordered kernel of G0 V G0. Return the legs to add inside G0.

    With x < y, G0 = -a(x)b(y)^T / W. Split the potential integral
    at x and y. The logarithmic-scale arrays la and lb attach the
    missing radial normalization. The middle term is a difference of
    primitives of V*a.b/W, never a difference of growing modes.
    """
    a, b, la, lb, w = pair
    low = _accumulate((a[:, 0] ** 2 + a[:, 1] ** 2) * vdr, la**2)
    high = _accumulate(((b[:, 0] ** 2 + b[:, 1] ** 2) * vdr)[::-1], lb[::-1] ** 2)[::-1]
    mid = _accumulate(
        (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]) * vdr / w, np.ones(len(w))
    )
    # Place an arbitrary common origin near the center of the grid.
    mid -= mid[len(mid) // 2]
    return (
        -b * (low / w)[:, None] + a * mid[:, None],
        -a * (high / w)[:, None] - b * mid[:, None],
    )


@njit(cache=True)
def _ordered(a, b, ratio, weight, trace, delta):
    """Integrate one ordered product with both orientations of the perturbation."""
    base = 0j
    perturbed = 0j
    for j in range(2):
        left = _accumulate(a[:, j], ratio)
        change = _accumulate(a[:, j] * delta[:, j], ratio)
        for k in range(2):
            if trace[j, k] == 0:
                continue
            coeff = trace[j, k]
            s, t = 0j, 0j
            for i in range(len(weight)):
                v = weight[i] * b[i, k]
                s += v * left[i]
                t += v * (change[i] + left[i] * delta[i, k])
            base += coeff * s
            perturbed += coeff * t
    return np.array([2 * base, perturbed])


@njit(cache=True)
def _contract(pair, born, photon, dr, g, trace, delta):
    a, b, la, lb, w = pair
    il, kr, ik = photon
    ratio = la * il
    weight = -ik * dr * g / w
    left = a * (g * dr)[:, None]
    result = _ordered(left, b, ratio, weight, trace, delta)
    if born is not None:
        c, d = born
        result += _ordered(c * (g * dr)[:, None], b, ratio, weight, trace, delta)
        result += _ordered(left, d, ratio, weight, trace, delta)
    return result


def _restored(zeta, order, radial):
    """Restore quadratic and cubic subtractions in momentum space.

    Use the inhomogeneous Dirac equation for the transforms of V*xi
    and V*a, avoiding products singular at the origin on an FFT grid.
    """
    r, g, delta = radial
    e = sqrt(1 - zeta * zeta)
    spin = _spin(zeta)
    x = 2 * zeta * r
    vc, vb = _fields(zeta, e, r, x)
    dr = np.log(r[-1] / r[0]) / (len(r) - 1) * r
    scalar = vc - dr @ (g * g * (vc + 2 * zeta * vb))
    offset = np.outer(scalar, spin) + 2 * np.outer(vb, spin[::-1])
    s, ws = uv._unit(order * 3)
    p = zeta * s / (1 - s) ** 2
    dp = ws * zeta * (1 + s) / (1 - s) ** 3
    norm = _normalization(zeta, e)
    a, b = np.array([uv._spinor(q, e, zeta, norm) for q in p]).T
    c, d = _fourier(r, g, delta)(np.log(p)).T
    u, v = _fourier(r, g, offset)(np.log(p)).T
    a, b = (e - 1) * a - p * p * b, (e + 1) * b - a
    c, d = (e - 1) * c - p * p * d - u, (e + 1) * d - c - v
    # Second Taylor coefficient of Eq. (A5), before the x integral.
    x, w = uv._unit(3 * order, True)
    h = x / (1 - x * (e * e - p[:, None] ** 2))
    m = (h + 2 * e * e * h * h) @ w
    n = (h + 2 * e * e * h * h) @ (w * x)
    f = h @ (w * x)
    values = []
    for u, v in ((a, b), (c, d)):
        density = a * u + b * v * p * p
        mass = a * u - b * v * p * p
        slash = e * density - (a * v + b * u) * p * p
        values.append(
            dp @ (p * p * (4 * mass * m - 2 * slash * n - 4 * e * density * f))
        )

    # Third power: symmetric V² on one leg, V on the other. Here
    # V is negative, G^(3)/6 enters with a minus sign.
    a2, b2 = _fourier(r, g * (zeta / r) ** 2, np.tile(spin, (len(r), 1)), bias=-1.0)(
        np.log(p)
    ).T
    c2, d2 = _fourier(r, g * (zeta / r) ** 2, delta, bias=-1.0)(np.log(p)).T
    m = (2 * e * h * h + 8 / 3 * e**3 * h**3) @ w
    n = (2 * e * h * h + 8 / 3 * e**3 * h**3) @ (w * x)
    f = (h + 2 * e * e * h * h) @ (w * x)
    cubic = []
    for u, v, uu, vv in ((a, b, a2, b2), (c, d, a2, b2), (a, b, c2, d2)):
        density = uu * u + vv * v * p * p
        mass = uu * u - vv * v * p * p
        slash = e * density - (uu * v + vv * u) * p * p
        cubic.append(-dp @ (p * p * (4 * mass * m - 2 * slash * n - 2 * density * f)))
    return np.array([values, [cubic[0], 0.5 * (cubic[1] + cubic[2])]]) / (4 * pi)


@njit(cache=True)
def _derivatives(k, z, r, u):
    """Energy derivatives of a homogeneous free leg with W split evenly.

    Free spinors depend only on lambda*r and lambda/(1+z), with
    lambda=sqrt(1-z*z). Half the latter power is assigned to each leg.
    """
    scale = 1 / (1 - z * z)
    rate = -z * scale
    lp = -(1 + z * z) * scale**2
    d = 0.5 * scale
    dp = z * scale**2
    ddd = np.empty_like(u)
    du = np.empty_like(u)
    dd = np.empty_like(u)
    for i in range(len(r)):
        a, b = u[i]
        x = -(1 + z) * r[i]
        y = (z - 1) * r[i]
        # M=r d/dr on this solution. M^2=(k^2+x*y)I.
        a1 = -k * a + x * b
        b1 = k * b + y * a
        m = k * k + x * y
        du[i, 0] = d * a + rate * a1
        du[i, 1] = -d * b + rate * b1
        dd[i, 0] = 0.5 * (
            (d * d + dp) * a + (2 * rate * d + lp) * a1 + rate * rate * (m * a + x * b)
        )
        dd[i, 1] = 0.5 * (
            (d * d - dp) * b + (-2 * rate * d + lp) * b1 + rate * rate * (m * b + y * a)
        )

        lpp = -2 * z * (3 + z * z) * scale**3
        dpp = (1 + 3 * z * z) * scale**3
        a2, b2 = m * a + x * b, m * b + y * a
        a3, b3 = (
            2 * x * y * a + m * a1 + x * (b + b1),
            2 * x * y * b + m * b1 + y * (a + a1),
        )
        for j, (t, t1, t2, t3, sign) in enumerate(
            ((a, a1, a2, a3, 1), (b, b1, b2, b3, -1))
        ):
            c0 = sign * (dpp + d**3) + 3 * d * dp
            c1 = lpp + 3 * (sign * (d * lp + dp * rate) + d * d * rate)
            c2 = 3 * (rate * lp + sign * d * rate * rate)
            ddd[i, j] = (c0 * t + c1 * t1 + c2 * t2 + rate**3 * t3) / 6
    return du, dd, ddd


@njit(cache=True)
def _subtract(pair, deriv, photon, dr, g, trace, delta, v):
    a, b, la, lb, w = pair
    il, kr, ik = photon
    (a1, a2, a3), (b1, b2, b3) = deriv
    ratio = la * il
    weight = -ik * dr * g * v / w
    left = (g * dr * v)[:, None]
    second = (
        _ordered(a * left, b2, ratio, weight, trace, delta)
        + _ordered(a1 * left, b1, ratio, weight, trace, delta)
        + _ordered(a2 * left, b, ratio, weight, trace, delta)
    )
    third = np.zeros(2, np.complex128)
    for u, w in ((a, b3), (a1, b2), (a2, b1), (a3, b)):
        third -= 0.5 * (
            _ordered(u * (left * v[:, None]), w, ratio, weight, trace, delta)
            + _ordered(u * left, w, ratio, weight * v, trace, delta)
        )
    return second, third


def _free_pair(k, energy, r):
    # Move the asymptotic start below the radial quadrature. The
    # artificial left-boundary error is amplified by V**3 at the
    # exchanged Coulomb vertices.
    extra = np.geomspace(r[0] * 1.0e-5, r[0], 200, endpoint=False)
    legs = vg._pair(k, 0.0, energy, np.r_[extra, r])
    return tuple(x[len(extra) :] for x in legs)


def _waves(zeta, omega, radial, deltas, cutoff):
    e = sqrt(1 - zeta * zeta)
    r, dr, g = radial[:3]
    energy = e + 1j * omega
    delta = deltas(np.log(r)) / _spin(zeta)
    result = np.zeros((3, cutoff, 2), complex)
    cache = {}
    for ell in range(cutoff + 2):
        photon = vg._yukawa(ell, omega, r)
        for k, other, tc, _ in vg._couplings(ell, zeta):
            if k != other or abs(k) > cutoff:
                continue
            if k not in cache:
                free = _free_pair(k, energy, r)
                cache[k] = (
                    vg._pair(k, zeta, energy, r),
                    free,
                    _born(free, -zeta * dr / r),
                )
                cache[k] = (
                    *cache[k],
                    (
                        _derivatives(k, energy, r, free[0]),
                        _derivatives(k, energy, r, free[1]),
                    ),
                )
            full, free, born, deriv = cache[k]
            change = delta if k in (ell, -ell - 1) else delta[:, ::-1]
            args = photon, dr, g, tc, change
            result[0, abs(k) - 1] += _contract(full, None, *args) - _contract(
                free, born, *args
            )
            second, third = _subtract(free, deriv, *args, -zeta / r)
            result[1, abs(k) - 1] += second
            result[2, abs(k) - 1] += third
        for k in tuple(cache):
            if abs(k) <= ell - 1:
                del cache[k]
    return result


def _many(zeta, points, order, cutoff, upper, radial):
    delta = CubicSpline(np.log(radial[0]), radial[2], extrapolate=False)
    grid, tree = vg._radial(zeta, points)
    # At omega=0 the two spin projections of the 1s reference pole
    # give the charge potential and the opposite current trace.
    r, dr, g, scalar, mag = grid
    perturbation = delta(np.log(r))
    a, b = _spin(zeta)
    vc = scalar + tree.sum()
    ref = np.array(
        [
            tree[0] - tree[1],
            (g * g * dr)
            @ (
                perturbation[:, 0] * (a * vc - 2 * b * mag)
                + perturbation[:, 1] * (b * vc - 2 * a * mag)
            ),
        ]
    )
    residues = []
    for omega in (0.001 * zeta * zeta, 0.0005 * zeta * zeta):
        residues.append(-omega * _waves(zeta, omega, grid, delta, 1)[0, 0].imag)
    pole = (4 * residues[1] - residues[0]) / 3
    # The Yukawa expansion has a linear term -omega in the
    # diagonal charge channel, zero for the orthogonal variation.
    pole[0] += 0.001 * zeta * zeta / 3
    parts = np.zeros((3, cutoff, 2))
    parts[0, 0] = ref * 0.5
    nodes, weights = uv._unit(order)
    left = 0.0
    for factor in (zeta / 4, zeta, 1.5, 4, 8, 16, 32):
        right = factor * zeta
        for u, weight in zip(
            left + (right - left) * nodes, weights * (right - left), strict=True
        ):
            rng, _ = vg._radial(zeta, points, u)
            waves = _waves(zeta, u, rng, delta, cutoff)
            parts -= waves.real * weight / pi
        left = right
        if factor == upper:
            break
    e = sqrt(1 - zeta * zeta)
    at_split = parts.copy()
    # Integrate the Wick tail from right to infinity by u=right/x.
    # Use x^(2*gamma-1) for the known Coulomb origin power. The
    # Jacobian and reciprocal weight are both included explicitly.
    xx, ww = roots_jacobi(order, 0.0, 2 * e - 1)
    for x, w in zip((xx + 1) * 0.5, ww / 2 ** (2 * e), strict=True):
        u = right / x
        weight = w * right / x ** (2 * e + 1)
        rng, _ = vg._radial(zeta, points, u)
        waves = _waves(zeta, u, rng, delta, cutoff)
        parts -= waves.real * weight / pi
    return ref, pole, parts, parts - at_split


def irreducible_1s2(z, *, points=1400, order=9, cutoff=16, split=16, momentum=80):
    """Point nucleus in the He-like 1s² ground state, Feynman gauge.

    Compute the irreducible screened self-energy only. The emitted
    diagonal F describes the independent H-like one-loop benchmark.
    The grid retains both signs of each Dirac channel through |kappa|
    = cutoff. Split is the start of the infinite Wick tail in units
    Z*alpha, not an energy cutoff. Momentum is the quadrature order.
    Accuracy is not certified by the choice of grid.
    """
    for value, lo, hi in (
        (z, 32, 92),
        (points, 850, 2200),
        (order, 6, 11),
        (cutoff, 2, 22),
        (momentum, 20, 100),
    ):
        if not isinstance(value, Integral) or not lo <= value <= hi:
            raise ValueError(f"expected integer in [{lo},{hi}]")
    if not isinstance(split, Integral) or split not in (8, 16, 32):
        raise ValueError("expected split 8, 16 or 32")
    z, points, order, cutoff, split, momentum = map(
        int, (z, points, order, cutoff, split, momentum)
    )
    zeta = z * ALPHA
    state = _state(zeta, 16384)
    overlap, ward, zero, one = _momentum(zeta, momentum, state)
    restore = _restored(zeta, momentum, state)
    reference, residue, partials, tail = _many(
        zeta, points, order, cutoff, split, state
    )
    if not (
        np.max(abs(overlap - [1.0, 0.0])) < 1e-7
        and np.max(abs(ward)) < 1e-5
        and np.max(abs(reference - residue)) < 1e-7
    ):
        raise ArithmeticError("normalization, Coulomb identity or pole failure")
    # First column in units F=pi DeltaE / (m alpha (Z alpha)^4);
    # second includes two placements of the orbital change on each
    # of two equivalent electrons, 4 alpha^2 m in electron volts.
    units = np.array([pi / zeta**4, 4 * HARTREE_EV])
    values = partials * units
    zero = zero * units
    one = one * units
    base = zero + one
    correction = restore * units
    ordinary = base + values[0].sum(axis=0)
    full = ordinary + (correction - values[1:].sum(axis=1)).sum(axis=0)
    if not np.isfinite(values).all() or not np.isfinite(full).all():
        raise ArithmeticError("nonfinite irreducible diagram")
    return dict(
        z=z,
        grid=[points, order, cutoff, split, momentum],
        overlap=overlap.tolist(),
        coulomb_defect=ward.tolist(),
        residue=reference.tolist(),
        pole_limit=residue.tolist(),
        zero=zero.tolist(),
        one=one.tolist(),
        restored=correction.tolist(),
        partials=values.tolist(),
        tail=(tail.sum(axis=1) * units).tolist(),
        ordinary=ordinary.tolist(),
        diagonal_F=full[0],
        irreducible_eV=full[1],
    )
