"""Table-free short-distance screening terms in two distinct expansions.

The 1/Z coefficients refer to a nonrelativistic point nucleus. Only a72
isolates the self-energy double logarithm. The m-alpha^5 logarithm belongs
to the sum of two-electron QED diagrams. No finite or high-Z extrapolation
is implicit. The finite-nucleus Uehling graphs below are instead the
vacuum-polarization part in an external Dirac field.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from numbers import Integral

import numpy as np
from scipy import linalg
from scipy.integrate import quad_vec
from scipy.interpolate import BSpline, CubicSpline
from scipy.special import expit

from atomx.angular.wigner import wigner_3j
from atomx.constants import ALPHA, BOHR_RADIUS_FM, C_SQ, HARTREE_EV, C
from atomx.corrections import dbsr_breit
from atomx.corrections.qed import _uehling_kernel
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.convol import ConvolCache, compute_slater_fk_cell
from atomx.numerics.bspline.dirac_assembly import _get_keep_grid, build_dirac_matrices
from atomx.numerics.bspline.knots import make_knots
from atomx.potentials.nuclear import _getcpr
from atomx.properties.transitions.kl_magnetic import _basis_values


@dataclass(frozen=True)
class Contact:
    """In scaled coordinates, d(sum <delta_i>)/d(1/Z) and <delta_12>."""

    nuclear: float
    pair: float

    @property
    def coefficients(self):
        """Return a51, a61 and a72 with L=log[(Z alpha)^-2].

        See Eqs. (9) and (19) of arXiv:1001.0406, Eqs. (22)-(25) of
        arXiv:2206.14161. a61 multiplies alpha L, not Z alpha L.
        """
        return np.array(
            [
                (4 * self.nuclear - 7 * self.pair) / 3,
                np.pi * self.pair / 2,
                -self.nuclear,
            ]
        )


@lru_cache(maxsize=4)
def _cardinals(n):
    """L_j(u_i u_q) for Gauss nodes u on [0,1]."""
    t, w = np.polynomial.legendre.leggauss(n)
    u = (t + 1) / 2
    vand = np.polynomial.legendre.legvander
    a = vand(2 * u[:, None] * u - 1, n - 1) @ np.linalg.inv(vand(t, n - 1))
    return u, w / 2, a


class _Slater:
    """Bounded within-cell Coulomb integral and its W-adjoint.

    Interpolating r^(-k-1) on the origin cell is unstable for large k.
    Scale the *inner* coordinate into [r_left,r_target] instead. The
    kernel ratio never exceeds one. Disjoint cells use exact separability.
    """

    def __init__(self, r, w, k):
        u, v, L = _cardinals(r.shape[1])
        width = w.sum(axis=1)[:, None]
        left = r[:, :1] - u[0] * width
        left[0] = 0.0
        a = (r - left) / r
        ratio = left[:, :, None] / r[:, :, None] + a[:, :, None] * u
        lower = a[:, :, None] * np.einsum("ciq,q,iqj->cij", ratio**k, v, L)
        self.local = lower + lower.transpose(0, 2, 1) * w[:, None, :] / w[:, :, None]
        self.inner = r**k
        self.outer = r ** (-k - 1)
        self.w = w

    def __call__(self, density):
        shape = density.shape
        x = density.reshape(-1, *self.w.shape)
        y = (self.local @ x.transpose(1, 2, 0)).transpose(2, 0, 1)
        before = np.sum(x * (self.w * self.inner), axis=-1)
        after = np.sum(x * (self.w * self.outer), axis=-1)
        y[:, 1:] += self.outer[1:] * np.cumsum(before[:, :-1], axis=1)[:, :, None]
        y[:, :-1] += self.inner[:-1] * np.cumsum(after[:, :0:-1], axis=1)[:, ::-1, None]
        return y.reshape(shape)


def _mesh(cells, order=10):
    if not isinstance(cells, Integral) or cells < 24:
        raise ValueError("at least 24 intervals are required")
    edges = 100 * np.linspace(0.0, 1.0, cells + 1) ** 1.5
    u, w = np.polynomial.legendre.leggauss(22)
    size = np.diff(edges)[:, None] / 2
    r = edges[:-1, None] + size * (1 + u)
    t = np.r_[np.zeros(order - 1), edges, np.full(order - 1, edges[-1])]
    b = BSpline(t, np.eye(len(t) - order)[:, 1:-1], order - 1)
    return r, size * w, b


class CoulombContact:
    """First-order contact response for hydrogenic 1s, 2s and 2p.

    Diagonalize the radial s Hamiltonian once. Both the discrete spectrum
    and the positive pseudocontinuum enter its reduced resolvent. Each
    external s orbital responds to the direct and signed exchange source
    of its partner. Doubles cannot connect to the reference through the
    one-body contact operator at this order.
    """

    def __init__(self, cells):
        r, w, b = _mesh(cells)
        p = b(r.ravel())
        dp = b.derivative()(r.ravel())
        self.r, self.w, self.p, self.dp = r, w, p, dp
        self.s = p.T @ (w.ravel()[:, None] * p)
        self.h = dp.T @ (w.ravel()[:, None] * dp) / 2 - p.T @ (
            (w / r).ravel()[:, None] * p
        )
        self.e, self.c = linalg.eigh(self.h, self.s)
        self.delta = b.derivative()(0.0)
        self.origin = self.delta @ self.c
        if max(abs(self.e[:2] - [-0.5, -0.125])) > 1e-9:
            raise ArithmeticError("lost radial reference")
        self.states = {"1s": 0, "2s": 1}
        self.waves = {
            k: (p @ self.c[:, i]).reshape(r.shape) for k, i in self.states.items()
        }
        self.waves["2p"] = r**2 * np.exp(-r / 2) / (2 * np.sqrt(6))
        self._potentials = {}
        self.spectral_error = 0.0
        self.residual = 0.0
        self.overlap = 0.0

    def _potential(self, density, k):
        if k not in self._potentials:
            self._potentials[k] = _Slater(self.r, self.w, k)
        return self._potentials[k](density)

    def _respond(self, a, b, exchange):
        if a not in self.states:
            return 0.0
        j = self.states[a]
        w = self.w
        x, y = self.waves[a], self.waves[b]
        k = int(b == "2p")
        direct = x * self._potential(y * y, 0)
        nonlocal_action = y * self._potential(x * y, k) / (2 * k + 1)
        f = self.p.T @ (w * (direct + exchange * nonlocal_action)).ravel()
        # A bordered solve removes exactly the pole and its component in f.
        z = self.s @ self.c[:, j]
        matrix = np.block(
            [[self.e[j] * self.s - self.h, z[:, None]], [z[None, :], np.zeros((1, 1))]]
        )
        rhs = np.r_[f, 0.0]
        t = linalg.solve(matrix, rhs, assume_a="sym")
        self.residual = max(self.residual, float(linalg.norm(matrix @ t - rhs)))
        self.overlap = max(self.overlap, float(abs(z @ t[:-1])))
        indices = np.arange(len(z)) != j
        spectral = self.origin[indices] @ (
            (self.c[:, indices].T @ f) / (self.e[j] - self.e[indices])
        )
        slope = self.delta @ t[:-1]
        self.spectral_error = max(self.spectral_error, float(abs(slope - spectral)))
        return self.origin[j] * slope / (2 * np.pi)

    def pair(self, a, b, exchange):
        """One pair. +1/-1 for singlet/triplet with distinct orbitals.

        A determinant uses 0 for opposite spins, -1 for equal spins.
        For p-p pairs the opposite-spin contact is the magnetic average,
        applicable when at least one spin sector of 2p is filled. No
        general open-p angular reduction is implied.
        """
        if a not in self.waves or b not in self.waves or exchange not in (-1, 0, 1):
            raise ValueError("unsupported shell or exchange symmetry")
        if (a == b and a != "2p" and exchange != 0) or (
            a == b == "2p" and exchange == 1
        ):
            raise ValueError("unsupported equivalent pair")
        d = self._respond(a, b, exchange) + self._respond(b, a, exchange)
        pair = np.sum(self.w * (self.waves[a] * self.waves[b] / self.r) ** 2) / (
            4 * np.pi
        )
        return Contact(float(d), float((1 + exchange) * pair))

    def neon_hole(self, hole, include_ll=True):
        """Diagonal trace for a single vacancy in 1s² 2s² 2p⁶.

        The spin-independent contact is scalar within each p manifold.
        Omitting the down-spin vacancy gives the same result by symmetry.
        """
        if hole not in ("K", "L1", "L2", "L3"):
            raise ValueError("expected one K or L vacancy")
        missing = {"K": "1s", "L1": "2s", "L2": "2p", "L3": "2p"}[hole]
        states = [
            (orb, spin)
            for orb, q in (("1s", 1), ("2s", 1), ("2p", 3))
            for spin in range(2)
            for _ in range(q - int(orb == missing and spin == 0))
        ]
        terms = {}
        for i, (a, s) in enumerate(states):
            for b, t in states[:i]:
                if include_ll or b == "1s":
                    key = b, a, -int(s == t)
                    terms[key] = terms.get(key, 0) + 1
        pair = np.zeros(2)
        for key, count in terms.items():
            x = self.pair(*key)
            pair += count * np.array([x.nuclear, x.pair])
        return Contact(*pair)


# On-shell subtraction and the free-electron loop of Eqs. (6), (9)
# of arXiv:quant-ph/9707015. Radial coordinates are in bohr.
_VP = 2 * ALPHA / (3 * np.pi)


@lru_cache(maxsize=1)
def _primitives():
    """Primitives of I(x) and x² I(x) on the existing kernel domain."""
    u = np.linspace(np.log(1e-10), np.log(80.0), 8193)
    x = np.exp(u)
    y = _uehling_kernel(x)
    return tuple(CubicSpline(u, y * x**p).antiderivative() for p in (1, 3))


def _moments(r, s, magnetic=True):
    """Angular average of I(2c d)/d and cos(theta) times that kernel.

    d is the separation. The change from polar angle to d gives
    d d(d)/(rs) with endpoints |r-s| and r+s. The logarithmic endpoint
    is integrable. Never sample the diagonal as a point interaction.
    """
    lo = np.log(np.clip(2 * C * abs(r - s), 1e-10, 80.0))
    hi = np.log(np.clip(2 * C * (r + s), 1e-10, 80.0))
    u, v = _primitives()
    monopole = (u(hi) - u(lo)) / (4 * C * r * s)
    if not magnetic:
        return monopole
    m2 = (v(hi) - v(lo)) / (2 * (2 * C) ** 3 * r * s)
    return monopole, ((r * r + s * s) * monopole - m2) / (2 * r * s)


class _Fermi:
    """Unscreened and Uehling potentials of the same spherical source."""

    def __init__(self, z, rms, n):
        self.z = z
        self.a = 2.30 / (4 * np.log(3.0))
        self.c = _getcpr(rms, self.a)
        self.end = (self.c + 45 * self.a) / BOHR_RADIUS_FM
        u, w = np.polynomial.legendre.leggauss(n)
        s = self.end * (u + 1) / 2
        charge = self._density(s) * w * self.end / 2
        self.norm = charge.sum()
        self.rms_fm = np.sqrt(charge @ (s * s) / self.norm) * BOHR_RADIUS_FM
        if abs(self.rms_fm - rms) > 1e-6:
            raise ArithmeticError("unresolved nuclear distribution")
        self.y = ((u + 1) / 2) ** 3
        self.w = 3 * ((u + 1) / 2) ** 2 * w / 2 / self.norm

    def _density(self, s):
        return s * s * expit((self.c - s * BOHR_RADIUS_FM) / self.a)

    def __call__(self, r):
        if r >= self.end:
            return -self.z / r
        q = 0.0
        for d in (-r, self.end - r):
            if d:
                s = r + d * self.y
                q += abs(d) * np.dot(self.w, self._density(s) / np.maximum(r, s))
        return -self.z * q

    def potential(self, rad):
        """Split at the target radius to resolve the logarithmic cusp."""
        r = rad[:, None]
        boundary = np.minimum(r, self.end)
        val = np.zeros(len(rad))
        for width in (-boundary, self.end - boundary):
            s = boundary + width * self.y
            val += ((_moments(r, s, False) * self._density(s)) @ self.w) * abs(
                width[:, 0]
            )
        return -self.z * _VP * val


def _photon(ws, x, n):
    """1s² spin singlet, photon frequency identically zero.

    Scalar form factor is P²+Q². The current is 2PQ times n cross
    sigma. Contracting two currents in a singlet gives -2 cos(theta),
    with the second minus from the photon metric. The Coulomb limit
    gives the ordinary 1s² Dirac-Coulomb-Breit pair as a control.
    """
    p, q = [
        BSpline(ws[k], v[: ws["ns" + c]], ws["ks" + c] - 1, extrapolate=False)
        for k, c, v in zip(("tp", "t"), ("p", "q"), x, strict=True)
    ]
    u, w = np.polynomial.legendre.leggauss(n)
    y = 1 - ((1 - u) / 2) ** 3
    w = w * 1.5 * ((1 - u) / 2) ** 2
    r = ws["gr"].reshape(-1, 1)
    s = r * y
    weight = 2 * (ws["grw"].reshape(-1, 1) * r) * w
    a, b = p(r), q(r)
    ap, bp = p(s), q(s)
    rho = weight * (a * a + b * b) * (ap * ap + bp * bp)
    current = weight * 8 * a * b * ap * bp
    j0, j1 = _moments(r, s)
    bare = np.array([np.sum(rho / r), np.sum(current * y / (3 * r))])
    vp = np.array([np.sum(rho * j0), np.sum(current * j1)]) * _VP
    return bare, vp


def _pair(ws, x, cache):
    return np.array(
        [
            compute_slater_fk_cell(*x, *x, ws, 0, cache),
            dbsr_breit.compute_dbsr_breit_energy([(*x, 2, -1, "1s")], ws),
        ]
    )


def _directional(ws, x, dx, cache):
    # The pair energy on the linear orbital path has degree four.
    return (
        _pair(ws, x - 2 * dx, cache)
        - 8 * _pair(ws, x - dx, cache)
        + 8 * _pair(ws, x + dx, cache)
        - _pair(ws, x + 2 * dx, cache)
    ) / 12


def screened_uehling_1s2(z, rms_fm, ns=160, n_quad=160):
    """Two renormalized Uehling screening graphs for He-like 1s².

    Bare nuclear Fermi potential with 2.30 fm skin. Full Dirac intermediate
    spectrum, all binding orders in the external spinors. One free loop
    only. No Wichmann-Kroll, excited-state, higher 1/Z or self-energy terms.
    Returns graph components and diagnostics, including an independent
    finite-field derivative of the pair.
    """
    if (
        not isinstance(z, Integral)
        or not 1 <= z <= 100
        or not np.isfinite(rms_fm)
        or not 2.0 <= rms_fm <= 8.0
        or not isinstance(ns, Integral)
        or ns < 80
        or not isinstance(n_quad, Integral)
        or n_quad < 48
    ):
        raise ValueError("expected Z=1..100, rms 2..8 fm, ns>=80 and n_quad>=48")
    r = rms_fm / BOHR_RADIUS_FM
    t = make_knots(ns, 11, r / 16, 75.0)
    t[np.argmin(abs(t - r))] = r
    ws = prepare_bspline_data(t, ns, 11, kinetic_balance=True, n_gauss=16)
    source = _Fermi(z, rms_fm, n_quad)
    h, s = build_dirac_matrices(ns, -1, z, ws, source)
    # solve_dirac discards the sea. Retain both signs in the same metric
    # and exactly its origin/cavity constraints.
    keep, ix = _get_keep_grid(ns, ws["nsp"], ws["nsq"], 1, 2)
    e, vectors = linalg.eigh(h[ix], s[ix])
    c = np.zeros((2 * ns, len(e)))
    c[keep] = vectors
    i = np.searchsorted(e, -C_SQ)
    gram = np.max(abs(c.T @ s @ c - np.eye(len(e))))
    if not (i > 0 and e[i] < e[i + 1] < 0 and gram < 1e-7):
        raise ArithmeticError("invalid Dirac spectrum")
    x = c[:, i].reshape(2, ns)
    w = ws["grw"].ravel() * source.potential(ws["gr"].ravel())
    field = np.zeros((len(e), len(e)))
    for k, comp in enumerate(("p", "q")):
        a = _basis_values(ws, comp) @ c[k * ns : (k + 1) * ns]
        field += a.T @ (w[:, None] * a)

    def tangent(part):
        return (c[:, part] @ (field[part, i] / (e[i] - e[part]))).reshape(2, ns)

    dx_neg, dx_pos = tangent(slice(None, i)), tangent(slice(i + 1, None))
    dx = dx_neg + dx_pos
    overlap = abs(x.ravel() @ s @ dx.ravel())
    cache = ConvolCache(ws)
    try:
        reference = _pair(ws, x, cache)
        orbital = _directional(ws, x, dx, cache)
        negative = _directional(ws, x, dx_neg, cache)
        # Independent finite nuclear VP field, including the entire sea.
        values = {}
        residual = 0.0
        retained = 1.0
        for step in (-0.25, -0.125, 0.125, 0.25):
            m = np.diag(e) + step * field
            vals, u = linalg.eigh(m, driver="evd")
            v = u[:, i]
            residual = max(residual, linalg.norm(m @ v - vals[i] * v))
            retained = min(retained, v[i] ** 2)
            values[step] = _pair(ws, (c @ v).reshape(2, ns), cache)
        finite = (
            4 * (values[0.125] - values[-0.125]) / 0.25
            - (values[0.25] - values[-0.25]) / 0.5
        ) / 3
    finally:
        cache.release_shared_banks()
    bare, photon = _photon(ws, x, n_quad)
    if not (overlap < 1e-8 and retained > 0.99 and residual < 1e-5):
        raise ArithmeticError("lost 1s root or response residual")
    return dict(
        z=int(z),
        ns=int(ns),
        n_quad=int(n_quad),
        rms_fm=source.rms_fm,
        dirac_Ha=e[i],
        negative_count=int(i),
        gram=gram,
        orthogonality=overlap,
        retained=retained,
        residual_Ha=residual,
        graph_a_eV=(orbital * HARTREE_EV).tolist(),
        negative_eV=(negative * HARTREE_EV).tolist(),
        graph_b_eV=(photon * HARTREE_EV).tolist(),
        finite_a_eV=(finite * HARTREE_EV).tolist(),
        bare_Ha=bare.tolist(),
        reference_Ha=reference.tolist(),
    )


# Scaled, nonrelativistic second-order doubles, in Hartree.
_LABELS = ("1s", "2s", "2p")
_L = (0, 0, 1)
_EN = (-0.5, -0.125, -0.125)


def _allowed(li, lj, la, lb):
    if (li + lj + la + lb) % 2:
        return ()
    return tuple(range(max(abs(li - la), abs(lj - lb)), min(li + la, lj + lb) + 1, 2))


def _c(la, ma, li, mi, k):
    return (
        (-1) ** ma
        * np.sqrt((2 * la + 1) * (2 * li + 1))
        * wigner_3j(2 * la, 2 * k, 2 * li, 0, 0, 0)
        * wigner_3j(2 * la, 2 * k, 2 * li, -2 * ma, 2 * (ma - mi), 2 * mi)
    )


def _angular(li, mi, lj, mj, la, ma, lb, mb, ranks):
    """Product of two spherical tensors contracted to a scalar."""
    return [
        (-1) ** (ma - mi) * _c(la, ma, li, mi, k) * _c(lb, mb, lj, mj, k) for k in ranks
    ]


def _magnetic_sum(li, mi, lj, mj, la, lb, same):
    d = _allowed(li, lj, la, lb)
    x = _allowed(lj, li, la, lb)
    n = len(d) + len(x)
    out = np.zeros((n, n))
    for ma in range(-la, la + 1):
        mb = mi + mj - ma
        if abs(mb) > lb:
            continue
        direct = _angular(li, mi, lj, mj, la, ma, lb, mb, d)
        reverse = _angular(lj, mj, li, mi, la, ma, lb, mb, x)
        amp = np.array(direct + [-v if same else 0.0 for v in reverse])
        # Equal spins enumerate each antisymmetric virtual pair twice.
        out += np.outer(amp, amp) / (1 + int(same))
    return out


def _virtual(radial, ell, exclude_n):
    p = radial.p
    cent = p.T @ ((radial.w / radial.r**2).ravel()[:, None] * p)
    e, c = linalg.eigh(radial.h + ell * (ell + 1) / 2 * cent, radial.s)
    idx = max(exclude_n - ell, 0)
    if abs(e[idx] + 0.5 / max(ell + 1, exclude_n + 1) ** 2) > 1e-7 and ell <= 2:
        raise ArithmeticError("wrong virtual state")
    return e[idx:], (p @ c[:, idx:]).T.reshape(-1, *radial.r.shape)


def _slater(radial, va, vb, i, j, k):
    pa = radial.waves[_LABELS[i]]
    pb = radial.waves[_LABELS[j]]
    pot = radial._potential(pb * vb, k)
    return (va * (pa * radial.w)).reshape(len(va), -1) @ pot.reshape(len(vb), -1).T


def _channel(radial, virtual, i, j, la, lb):
    """Bilinear form on signed direct/exchange multipoles."""
    ea, va = virtual[la]
    eb, vb = virtual[lb]
    mats = [
        _slater(radial, va, vb, a, b, k)
        for a, b in ((i, j), (j, i))
        for k in _allowed(_L[a], _L[b], la, lb)
    ]
    if not mats:
        return None
    de = (ea[:, None] + eb - _EN[i] - _EN[j]).ravel()
    if np.min(de) <= 0:
        raise ArithmeticError("nonpositive excitation energy")
    u = np.array(mats).reshape(len(mats), -1)
    return -(u / de) @ u.T


def _occupied_pairs(vacancy):
    roots = [
        (i, m, spin)
        for i, l in enumerate(_L)
        for m in range(-l, l + 1)
        for spin in (0, 1)
        if (i, m, spin) != vacancy
    ]
    pairs = {}
    for (i, m, s), (j, n, t) in combinations(roots, 2):
        key = i, j, m, n, s == t
        pairs[key] = pairs.get(key, 0) + 1
    return pairs


def double_excitations(radial, lmax=10):
    """Coulomb doubles in a frozen n<=2 hole space, resolved by shell.

    Histories are increments at max(l_a,l_b)=0,...,lmax. K, L1 and the
    two magnetic representatives of L23 all have exactly the same virtual
    space. No singles, continuum filling channels, recoil or relativity.
    The separate helium limit includes n=2 virtuals.
    """
    if not isinstance(lmax, Integral) or not 0 <= lmax <= 16:
        raise ValueError("expected maximum virtual angular momentum 0..16")
    holes = {"K": (0, 0, 0), "L1": (1, 0, 0), "L23": (2, 0, 0), "L23_m1": (2, 1, 0)}
    pairs = {h: _occupied_pairs(v) for h, v in holes.items()}
    all_pairs = set().union(*pairs.values())
    out = {
        h: {
            f"{a}-{b}": np.zeros(lmax + 1)
            for i, a in enumerate(_LABELS)
            for b in _LABELS[i:]
        }
        for h in holes
    }
    helium = []
    virtual = {}
    for ell in range(lmax + 1):
        e, v = _virtual(radial, ell, 1)
        m = _slater(radial, v, v, 0, 0, ell)
        helium.append(float(-np.sum(m * m / (e[:, None] + e + 1)) / (2 * ell + 1)))
        virtual[ell] = _virtual(radial, ell, 2) if ell < 2 else (e, v)
    for la in range(lmax + 1):
        for lb in range(max(0, la - 2), min(lmax, la + 2) + 1):
            for i in range(3):
                for j in range(i, 3):
                    form = _channel(radial, virtual, i, j, la, lb)
                    if form is None:
                        continue
                    key = f"{_LABELS[i]}-{_LABELS[j]}"
                    for pair in sorted(all_pairs):
                        a, b, m, n, same = pair
                        if (a, b) != (i, j):
                            continue
                        weights = _magnetic_sum(_L[i], m, _L[j], n, la, lb, same)
                        term = np.sum(weights * form)
                        for h in holes:
                            out[h][key][max(la, lb)] += pairs[h].get(pair, 0) * term
    return dict(
        helium=helium,
        holes={h: {k: v.tolist() for k, v in row.items()} for h, row in out.items()},
    )


def hydrogen_logarithm(nmax=20000):
    """TRK sum, acceleration moment and 1s Bethe logarithm from the spectrum.

    Analytic hydrogen dipole strengths, including the delta-E continuum.
    The moments use E in Hartree and log(2 E). No input Lamb shift.
    """
    if not isinstance(nmax, Integral) or nmax < 2:
        raise ValueError("expected a bound-state cutoff n >= 2")
    n = np.arange(2.0, nmax + 1.0)
    f = (
        256
        / (3 * n**3)
        * np.exp((2 * n - 4) * np.log1p(-1 / n) - (2 * n + 4) * np.log1p(1 / n))
    )

    def moments(t):
        return np.array([np.ones_like(t), 1.5 * t * t, 0.75 * t * t * np.log(2 * t)])

    def continuous(p):
        y = np.exp(-4 * np.arctan(p) / p) / (-np.expm1(-2 * np.pi / p))
        return 256 * p * y / (3 * (1 + p * p) ** 4) * moments(0.5 * (1 + p * p))

    bound = moments(0.5 * (1 - n**-2)) @ f
    continuum, err = quad_vec(continuous, 0, np.inf, epsabs=1e-11, epsrel=1e-11)
    if err > 1e-9:
        raise ArithmeticError("hydrogen continuum unresolved")
    return bound + continuum


def bethe_response_1s2(radial, *, gauge="acceleration"):
    """First derivative of log(k0/Z²) and full NRQED a50 for 1s² only.

    In acceleration gauge the electron-electron force cancels in the
    total acceleration. In velocity gauge differentiate the splines
    directly. Both include the external-state and internal insertions.
    This is not a relativistic vertex calculation.
    """
    if gauge not in ("velocity", "acceleration"):
        raise ValueError("expected velocity or acceleration gauge")
    b = radial
    s = b.waves["1s"]
    e, p = _virtual(b, 1, 0)
    den = e - b.e[0]
    direct = b._potential(s * s, 0)
    rhs = b.p.T @ (b.w * s * direct).ravel()
    ds_coeff = b.c[:, 1:] @ ((b.c[:, 1:].T @ rhs) / (b.e[0] - b.e[1:]))
    ds = (b.p @ ds_coeff).reshape(s.shape)
    if gauge == "velocity":
        # The real gradient is anti-Hermitian, reversing the pp contribution.
        def gradient(coeff, wave):
            return (b.dp @ coeff).reshape(s.shape) - wave / b.r

        source, response = gradient(b.c[:, 0], s), gradient(ds_coeff, ds)
        sign = 1
    else:
        source, response = s / b.r**2, ds / b.r**2
        sign = -1
    v = np.sum(p * (b.w * source), axis=(1, 2))
    # pp double excitations. The dipole z component couples m=0;
    # its angular 1/3 cancels against the sum over Cartesian directions.
    k = _slater(b, p, p, 0, 0, 1) / 3
    dv = (
        np.sum(p * (b.w * response), axis=(1, 2))
        + sign * (k / (den[:, None] + den)) @ v
    )
    flat = p.reshape(len(e), -1)
    j = flat @ ((b.w * direct).ravel()[:, None] * flat.T)
    shift = np.sum(b.w * direct * s * s)
    insertion = j + k - shift * np.eye(len(e))

    def probe(f, fp):
        # First divided difference implements the matrix-function derivative.
        gaps = den[:, None] - den
        np.fill_diagonal(gaps, 1.0)
        kernel = (f[:, None] - f) / gaps
        np.fill_diagonal(kernel, fp)
        return 2 * v @ (v * f), 4 * v @ (dv * f), 2 * v @ ((insertion * kernel) @ v)

    if gauge == "velocity":
        d, dd1, dd2 = probe(den, np.ones_like(den))
        n, dn1, dn2 = probe(np.log(2 * den) * den, 1 + np.log(2 * den))
    else:
        d, dd1, dd2 = probe(1 / den, -1 / den**2)
        n, dn1, dn2 = probe(np.log(2 * den) / den, (1 - np.log(2 * den)) / den**2)
    slope = (np.array([dn1, dn2]) - n / d * np.array([dd1, dd2])) / d

    def value(t):
        omega, u = linalg.eigh(np.diag(den) + t * insertion)
        weights = (u.T @ (v + t * dv)) ** 2
        weights = weights * omega if gauge == "velocity" else weights / omega
        return weights @ np.log(2 * omega) / sum(weights)

    def central(h):
        return (value(h) - value(-h)) / (2 * h)

    check = (4 * central(0.005) - central(0.01)) / 3
    trk, moment, beta = hydrogen_logarithm()
    contact = b.pair("1s", "1s", 0)
    # The convolution of two 1s densities is exp(-2r)(1+2r+4r²/3)/(8π).
    # Its finite-part radial integral gives Q, Eq. (11) of arXiv:1001.0406.
    q = contact.pair * (4 / 3 - np.log(2))
    a50 = (
        164 / 15 * contact.pair
        - 14 / 3 * q
        + 4 / 3 * ((19 / 30 - beta) * contact.nuclear - 2 / np.pi * sum(slope))
    )
    return dict(
        trk=trk,
        moment=moment,
        beta=beta,
        box_beta=n / d,
        normalization=d,
        derivative_sum_rule_error=dd1 + dd2 - 2 * np.pi * contact.nuclear,
        external=slope[0],
        insertion=slope[1],
        derivative=sum(slope),
        finite_field=check,
        a50=a50,
    )
