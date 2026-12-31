"""First 1/Z coefficient of the spin-independent two-electron mα⁵ energy.

This is a separate NRQED expansion, not a correction to a relativistic CI.
The Bethe logarithm uses the real part of x log(2|x|) and its full first
variation including both external states. The radial box is in Z*r units.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg as la
from scipy.interpolate import BSpline
from scipy.special import roots_laguerre, roots_legendre

from atomx.numerics.bspline import basis, knots
from atomx.numerics.yk import yk_flat, yk_partial_matrices
from atomx.physics.csf.breit_ci import _clm


@dataclass(frozen=True)
class Leading:
    """Coefficients in Ha × (Zα)^3, at order Z⁻¹ relative to the one-body term."""

    n: int
    multiplicity: int
    nuclear_contact_derivative: float
    pair_contact: float
    araki_sucher: float
    bethe: float
    bethe_derivative: float
    moment: float
    external: float
    internal: float
    moment_derivative: float
    first_coulomb: float

    @property
    def a51(self):
        return 4 / 3 * self.nuclear_contact_derivative - 7 / 3 * self.pair_contact

    @property
    def a50(self):
        rho0 = (2 if self.n == 1 else 1) / np.pi
        return (
            164 / 15 * self.pair_contact
            - 14 / 3 * self.araki_sucher
            + 4
            / 3
            * (
                (19 / 30 - self.bethe) * self.nuclear_contact_derivative
                - rho0 * self.bethe_derivative
            )
        )


def _multipoles(x, y, a, b):
    """Angular part of <x y|r12⁻¹|a b>, with (l,m) on each leg."""
    l, m = x
    k, n = y
    i, j = a
    h, f = b
    q = m - j
    for u in range(min(l + i, k + h) + 1):
        t = (
            (-1) ** q
            * _clm(l, 2 * m, u, 2 * q, i, 2 * j)
            * _clm(k, 2 * n, u, -2 * q, h, 2 * f)
        )
        if t:
            yield u, t


def _araki(n, sign, order=48):
    """Regularized Q in scaled coordinates, Euler constant included analytically."""
    if n == 1:
        return (4 / 3 - np.log(2)) / (8 * np.pi)
    # For fixed distance u use xi=r1+r2-u and z=(r1-r2)/u.
    x, w = roots_laguerre(order)
    y, v = roots_legendre(order)
    rate = 1 + 1 / n
    xi = x[:, None, None] / rate
    z = y[None, :, None]

    def poly(r):
        return r / np.sqrt(24) if n == 2 else 4 / 81 / np.sqrt(6) * r * (6 - r)

    def density(u):
        a = 0.5 * (xi + u * (1 + z))
        b = 0.5 * (xi + u * (1 - z))
        prod = a * b
        dot = 0.5 * (a * a + b * b - u * u)
        t = prod * poly(b) ** 2 * np.exp(-(rate + (1 - 1 / n) * z) * u)
        t += sign * dot * poly(a) * poly(b) * np.exp(-rate * u)
        return np.einsum("i,j,ijk->k", w, v, t) / (rate * 4 * np.pi)

    contact = density(np.zeros(1))[0]
    u = (1 + y) / (1 - y)
    return v @ ((density(u) - contact * np.exp(-u)) / u * 2 / (1 - y) ** 2)


def _log(x):
    return np.log(np.where(x != 0, 2 * abs(x), 1.0))


def _divided(x, y):
    """Fréchet multiplier. Degenerate zero gaps have zero external currents."""
    t = _log(x)
    u = _log(y)
    d = x[:, None] - y
    p = (x * t)[:, None] - (y * u)
    out = np.divide(
        p, d, out=np.broadcast_to(t[:, None] + 1, d.shape).copy(), where=d != 0
    )
    # Same-sign near degeneracies need log1p before the division.
    i, j = np.nonzero((abs(d) < 0.5 * abs(y)) & (d != 0))
    out[i, j] = u[j] + (x[i] / d[i, j]) * np.log1p(d[i, j] / y[j])
    return out


def _radial(ns, inner):
    """Unperturbed one-electron spectrum, including continuum pseudostates."""
    ks = 9
    t = knots.make_knots(ns, ks, inner, 120.0)
    gr, gw = basis.setup_gauss_points(t, ns, ks, 2 * ks + 1)
    r, w = gr.ravel(), gw.ravel()
    b = BSpline(t, np.eye(ns)[:, 1:-1], ks - 1)
    f = b(r)
    d = b(r, nu=1)
    s = f.T @ (w[:, None] * f)
    kin = d.T @ (w[:, None] * d) * 0.5
    states = {}
    for l in (0, 1, 2):
        h = kin + f.T @ ((w * (l * (l + 1) / (2 * r * r) - 1 / r))[:, None] * f)
        e, x = la.eigh(h, s, driver="gv")
        y, dy = (f @ x).T, (d @ x).T
        # Keep external Coulomb orbitals analytic at the cusp. Also use
        # them on internal lines in case of equal bound-state identities.
        if l == 0:
            e[0] = -0.5
            y[0] = 2 * r * np.exp(-r)
            dy[0] = 2 * (1 - r) * np.exp(-r)
        if l == 1:
            e[0] = -0.125
            y[0] = r * r * np.exp(-r / 2) / np.sqrt(24)
            dy[0] = (2 * r - r * r / 2) * np.exp(-r / 2) / np.sqrt(24)
            e[1] = -0.5 / 9
            y[1] = 4 / 81 / np.sqrt(6) * r * r * (6 - r) * np.exp(-r / 3)
            dy[1] = (
                4
                / 81
                / np.sqrt(6)
                * (2 * r * (6 - r) - r * r - r * r * (6 - r) / 3)
                * np.exp(-r / 3)
            )
        states[l] = e, y, dy
    return gr, gw, states


def leading(n, multiplicity, *, ns=110, inner=1e-5):
    """Order mα⁵ spin average for 1s² or 1s np with n=2,3 and 2S+1=1,3.

    Returns the coefficients of ln[(Zα)^(-2)] and its accompanying constant.
    The triplet value is a centroid over J=0,1,2. Do not interpret it as the
    J=1 triplet partner. The anomalous fine structure is not part of this trace.
    """
    if (
        type(n) is not int
        or n not in (1, 2, 3)
        or type(multiplicity) is not int
        or multiplicity not in (1, 3)
        or (n == 1 and multiplicity != 1)
    ):
        raise ValueError("expected 1s² singlet or 1s 2p/3p singlet or triplet")
    if type(ns) is not int or not 80 <= ns <= 170 or not 1e-6 <= inner <= 1e-2:
        raise ValueError("invalid NR spectral grid")
    gr, gw, spec = _radial(ns, inner)
    r, w = gr.ravel(), gw.ravel()
    size = ns - 2
    sign = 2 - multiplicity
    core = (0, 0)
    target = (int(n > 1), 0)
    idx = {core: 0, target: max(0, n - 2)}
    energy = -0.5 - 0.5 / n**2

    def e(x):
        return spec[x[0]][0]

    def wave(x):
        return spec[x[0]][1]

    def orbital(x):
        return wave(x)[idx[x]]

    def potential(k, p):
        return yk_flat(p, r, w, len(r), k, *gr.shape, *yk_partial_matrices(gr.shape[1]))

    @lru_cache(maxsize=12)
    def cross(k, l, y):
        # Only one momentum leg varies at each vertex of the sandwich.
        return np.array([potential(k, u * orbital(y)) for u in spec[l][1]])

    def grad(x, y, q):
        l, m = x
        k, h = y
        coef = _clm(l, 2 * m, 1, 2 * q, k, 2 * h)
        if not coef:
            return np.zeros((size, size))
        return (
            coef
            * (wave(x) * w)
            @ (spec[k][2] + (k if l < k else -k - 1) * wave(y) / r).T
        )

    a, b = orbital(core), orbital(target)
    source = a * potential(0, b * b)
    if n > 1:
        source += sign * b * potential(1, a * b) / 3
    shift = (w * a) @ source
    # Reduced s-wave Coulomb Green function at the origin after projecting
    # out the 1s pole. For the ground state both electrons contribute.
    rho = (
        (1 + int(n == 1))
        * 2
        / np.pi
        * ((w * a * (r + np.log(r) - 0.5 / r)) @ (source - shift * a))
    )

    @lru_cache(maxsize=48)
    def delta(x, y):
        """Initial state response, stored one allowed angular sector at a time."""
        mat = np.zeros((size, size))
        for c, d, phase in ((core, target, 1), (target, core, sign)):
            for k, g in _multipoles(x, y, c, d):
                mat += g * phase * (wave(x) * orbital(c) * w) @ cross(k, y[0], d).T
        den = energy - e(x)[:, None] - e(y)
        for i in range(n):
            for j in range(n):
                if {x[0] + 1 + i, y[0] + 1 + j} == {1, n}:
                    mat[i, j] = 0
                    den[i, j] = 1.0
        return mat / den

    def vertex(x, b, y, c):
        """V−δE between (x,b) and (y,c) including the exchanged ket."""
        mat = np.zeros((size, size))
        for k, g in _multipoles(x, b, y, c):
            mat += g * (wave(x) * w * potential(k, orbital(b) * orbital(c))) @ wave(y).T
        if x == y and b == c:
            mat -= shift * np.eye(size)
        for k, g in _multipoles(x, b, c, y):
            mat += sign * g * (wave(x) * w * orbital(c)) @ cross(k, y[0], b).T
        if x == c and y == b:
            mat[idx[c], idx[b]] -= sign * shift
        return mat

    def pert(x, b, q):
        """Both gradient insertions on the perturbed ket."""
        out = np.zeros(size)
        for i in (x[0] - 1, x[0] + 1):
            t = (i, x[1] - q)
            if i >= abs(t[1]) and abs(i - b[0]) <= 1:
                out += grad(x, t, q) @ delta(t, b)[:, idx[b]]
        for i in (b[0] - 1, b[0] + 1):
            t = (i, b[1] - q)
            if i >= abs(t[1]) and abs(i - x[0]) <= 1:
                out += delta(x, t) @ grad(b, t, q)[idx[b]]
        return out

    # Each spectator is fixed, so the full two-particle Fréchet element
    # needs products of radial matrices rather than a pair-space diagonalization.
    moment = np.zeros(2)
    internal = np.zeros(2)
    external = np.zeros(2)
    for q in (-1, 0, 1):
        eta = []
        for initial, spectator, phase in ((core, target, 1), (target, core, sign)):
            for l in (initial[0] - 1, initial[0] + 1):
                if l < abs(q):
                    continue
                x = (l, q)
                amp = phase * grad(x, initial, q)[:, idx[initial]]
                gap = e(x) - e(initial)[idx[initial]]
                ii = initial[0] + idx[initial] - l
                if ii >= 0:
                    # Same hydrogenic n: p = i [H,r] has exactly zero entry.
                    gap[ii] = 0
                    amp[ii] = 0
                eta.append((x, spectator, amp, gap))
        for x, b1, g, gap in eta:
            functions = np.vstack([gap, gap * _log(gap)])
            external += 2 * (functions @ (g * pert(x, b1, q)))
            for y, c, u, dy in eta:
                if x == y and b1 == c:
                    moment += functions @ (g * u)
                if x == c and y == b1:
                    moment += sign * functions[:, idx[c]] * g[idx[c]] * u[idx[b1]]
                mat = vertex(x, b1, y, c)
                internal += np.array([g @ mat @ u, g @ (mat * _divided(gap, dy)) @ u])
    scale = 1 + int(n == 1)
    moment /= scale
    external /= scale
    internal /= scale
    deriv = external + internal
    c0 = moment[1] / moment[0]
    c1 = (deriv[1] - deriv[0] * c0) / moment[0]
    contact = (1 + sign) / scale * (w @ (a * b / r) ** 2) / (4 * np.pi)
    if abs(moment[0] - 2 * scale) > 1e-5 or abs(deriv[0] - 2 * np.pi * rho) > 1e-5:
        raise ArithmeticError(
            "moment or its variation is inconsistent with nuclear contact"
        )
    return Leading(
        n,
        multiplicity,
        rho,
        contact,
        _araki(n, sign),
        c0,
        c1,
        moment[0],
        external[1],
        internal[1],
        deriv[0],
        shift,
    )


@dataclass(frozen=True)
class Spin:
    """1s np coefficients added to the spin centroid in order J=0,1,2."""

    nuclear_so: float
    exchange_so: float
    tensor: float
    mixing: float

    @property
    def fine(self):
        return (
            np.array([2, 1, -1]) * (self.nuclear_so + self.exchange_so)
            + np.array([-2, 1, -0.2]) * self.tensor
        )


def _nuclear_spin(n, ns, inner):
    gr, gw, spec = _radial(ns, inner)
    r, w = gr.ravel(), gw.ravel()
    e, u, _ = spec[1]
    a = spec[0][1][0]
    b = u[n - 2]

    def potential(k, p):
        return yk_flat(p, r, w, len(r), k, *gr.shape, *yk_partial_matrices(gr.shape[1]))

    radial = u @ (w * b / r**3)
    active = np.arange(len(e)) != n - 2
    g = radial[active] / (e[n - 2] - e[active])
    direct = u @ (w * b * potential(0, a * a))
    exchange = u @ (w * a * potential(1, a * b)) / 3
    # One-body anomalous spin-orbit coupled to the first wavefunction
    # variation. The exchange cancels from the singlet-triplet average.
    j = g @ direct[active]
    k = g @ exchange[active]
    return -(j - k) / (2 * np.pi), -np.sqrt(2) * j / (2 * np.pi)


def _magnetic_spin(n, order):
    """Trace over J=1 in a Cartesian p basis, one triangle r1>=r2."""
    g, w = roots_legendre(order)
    x = 0.5 * (g + 1)
    R = (10 * x / (1 - x))[:, None, None]
    wr = (5 * w / (1 - x) ** 2)[:, None, None]
    t = (1 - x**3)[None, :, None]
    z = (x**3)[None, None, :]
    wt = 1.5 * w * x * x
    mu = 1 - 2 * z * (1 - t + t * z)
    h = 1 - t + 2 * t * z
    s1 = 2 * np.exp(-R)
    s2 = 2 * np.exp(-t * R)

    def p_over_r(r):
        if n == 2:
            y = np.exp(-r / 2) / np.sqrt(24)
            return y, -y / 2
        y = 4 / (81 * np.sqrt(6)) * np.exp(-r / 3)
        return (6 - r) * y, -(1 + (6 - r) / 3) * y

    g1, d1 = p_over_r(R)
    g2, d2 = p_over_r(t * R)
    # Antisymmetric spatial vector T=u e1+v e2, ei unit position vectors.
    # For r=r1-r2, mu=e1.e2 and |r|=R h. The magnetic contact is zero.
    u = -s2 * g1 * R
    v = s1 * g2 * t * R
    dot = R * (u * (1 - t * mu) + v * (mu - t))
    tensor = ((u + v) ** 2 + 2 * u * v * (mu - 1) - 3 * (dot / (R * h)) ** 2) / 3
    # B_i=(T.r) div_i T - sum_ab T_a r_b partial_ia T_b
    b1 = (-v * u + s2 * d1 * R * v) * t * R * (1 - mu**2) - 2 * s2 * g1 * dot
    b2 = (s1 * d2 * t * R * u + u * v) * R * (1 - mu**2) + 2 * s1 * g2 * dot
    # Equal anomalous coefficients for spin-own and spin-other orbit.
    # Only the symmetric spin combination survives, no off-diagonal term.
    so = (b1 - b2) / 3
    weight = (
        3
        / (4 * np.pi)
        * R**2
        * t**2
        / h**2
        * wr
        * wt[None, :, None]
        * wt[None, None, :]
    )
    return np.sum(weight * so), np.sum(weight * tensor)


def spin(n, *, ns=110, inner=1e-5, order=32):
    """Anomalous-moment part of a50 in the LS phase of Yerokhin et al. (2022).

    The sign of the singlet-triplet basis is fixed by the unperturbed
    one-electron spin-orbit matrix, whose off-diagonal is negative.
    """
    if type(n) is not int or n not in (2, 3):
        raise ValueError("1s 2p or 1s 3p required")
    if (
        type(ns) is not int
        or not 80 <= ns <= 170
        or not 1e-6 <= inner <= 1e-2
        or type(order) is not int
        or not 16 <= order <= 80
    ):
        raise ValueError("invalid spin quadrature budget")
    nuclear, mix = _nuclear_spin(n, ns, inner)
    so, tensor = _magnetic_spin(n, order)
    return Spin(nuclear, so, tensor, mix)
