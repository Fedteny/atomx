"""Leading screened vacuum polarization of heliumlike 1s², 1s np, n=2,3.

Atomic units. Point nuclear source, first order in interelectronic exchange,
real Feynman-gauge amplitudes. The free-loop insertion in the exchanged
photon and the external-field orbital/energy response are separate.
No screened self-energy or two-photon exchange is included. See
docs/gw_feedback/qed.md for normalization and scope.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement

import numba as nb
import numpy as np
from scipy import linalg as la
from scipy.interpolate import BSpline
from scipy.special import roots_legendre, spherical_jn, spherical_yn

from atomx.angular.clebsch import clebsch_gordan
from atomx.constants import ALPHA, C
from atomx.corrections import qed
from atomx.corrections.qedmod import wk
from atomx.methods import pair_dyson as pair
from atomx.numerics.bspline import basis, knots
from atomx.numerics.bspline import dirac_assembly as da
from atomx.physics.csf import breit_ci
from atomx.physics.dirac import hydrogenic_dirac_energy

CORE = (1, -1)
ORBITALS = (CORE, (2, 1), (2, -2), (3, 1), (3, -2))
# rank 3 suffices: one leg always has 1s, and each current flips P/Q.
_RANK = 4


@dataclass(frozen=True)
class _Bound:
    energy: float
    derivative: float
    spinor: np.ndarray
    response: np.ndarray
    sea: np.ndarray


def _bound(z, ns, *, with_wk, field=0.0):
    """Full positive and negative Dirac spectrum, orthogonal first derivative."""
    k = 11
    mesh = knots.make_knots(ns, k, 1e-5 / z, 120.0 / z)
    ws = basis.prepare_bspline_data(mesh, ns, k, kinetic_balance=True)
    v = qed.uehling_potential(ws["gr"], z)
    if with_wk:
        v += wk.V_wichmann_kroll_fmn(ws["gr"], z)
    keep, ix = da._get_keep_grid(ns, ws["nsp"], ws["nsq"], 1, 2)
    ue = np.zeros((2 * ns, 2 * ns))
    for offset, part in [(0, "p"), (ns, "q")]:
        order = ws["ks" + part]
        ue[offset : offset + ns, offset : offset + ns] = da.overlap_matrix(
            ws["nv"], order, ns, ws["bsp_" + part], ws["grw"] * v
        )
    ue = ue[ix]
    states = {}
    for kap in (-1, 1, -2):
        h, s = da.build_dirac_matrices(ns, kap, z, ws)
        h = h[ix] + field * ue
        s = s[ix]
        e, x = la.eigh(h, s)
        for key in ORBITALS:
            n, kk = key
            if kk != kap:
                continue
            ref = hydrogenic_dirac_energy(n, kap, z)
            i = np.argmin(abs(e - ref))
            if abs(e[i] - ref) > 1e-3 * abs(ref):
                raise ArithmeticError("unresolved Dirac pole")
            col = x[:, i].copy()
            if col[np.argmax(abs(col[: ws["nsp"] - 3]))] < 0:
                col *= -1
            value = col @ ue @ col
            weights = x.T @ (ue @ col)
            gap = e[i] - e
            gap[i] = 1
            weights[i] = 0.0
            weights /= gap
            y = x @ weights
            sea = x @ np.where(e < -C * C, weights, 0.0)
            if abs(y @ s @ col) > 1e-10:
                raise ArithmeticError("orbital response is not orthogonal")

            def embed(q):
                a = np.zeros(2 * ns)
                a[keep] = q
                return a.reshape(2, ns)

            states[key] = _Bound(e[i], value, embed(col), embed(y), embed(sea))
    return states, ws


def _radial_grid(z, order):
    """Lower triangle (r<R) with cubic clustering at the coincidence cusp."""
    x, w = roots_legendre(order)
    panels = np.r_[0.0, np.geomspace(1e-4, 120, 18)] / z
    delta = np.diff(panels) / 2
    R = (panels[:-1, None] + delta[:, None] * (1 + x)).ravel()
    dR = (delta[:, None] * w).ravel()
    x, w = roots_legendre(4 * order)
    u = (x + 1) / 2
    a = 1.0 - u**3
    return (
        np.outer(R, a).ravel(),
        np.repeat(R, len(a)),
        np.outer(R * dR, 1.5 * u**2 * w).ravel(),
    )


def _sample(states, ws, r):
    """Evaluate P,Q and both perturbed columns in one pass per spline order."""
    cols = np.array([[p.spinor, p.response, p.sea] for p in states.values()])
    data = []
    for j, (t, order) in enumerate([("tp", "ksp"), ("t", "ksq")]):
        spl = BSpline(ws[t], np.moveaxis(cols[:, :, j], -1, 0), ws[order] - 1)
        data.append(spl(r).transpose(1, 2, 0))
    matrix = np.stack(data, axis=2)
    return dict(zip(states, matrix, strict=True))


def _free(r, R, omega):
    """Racah multipoles of cos(ωr12/c)/r12 and their signed derivative."""
    if not omega:
        val = (r[None] / R) ** np.arange(_RANK)[:, None] / R
        return val, np.zeros_like(val)
    q = abs(omega) / C
    l = np.arange(_RANK)[:, None]
    j = spherical_jn(l, q * r)
    y = spherical_yn(l, q * R)
    v = -(2 * l + 1) * q * (j * y)
    dv = v / omega - (2 * l + 1) * q * np.sign(omega) / C * (
        r * spherical_jn(l, q * r, True) * y + R * spherical_yn(l, q * R, True) * j
    )
    return v, dv


@nb.njit(cache=True)
def _yukawa(r, R, masses, weights):
    """Scaled modified spherical Bessel recurrence, exact multipoles 0 to 3."""
    out = np.zeros((4, len(r)))
    for i in range(len(r)):
        for k in range(len(masses)):
            m, w = masses[k], weights[k]
            x = m * r[i]
            y = m * R[i]
            amp = np.exp(-m * (R[i] - r[i])) * w / R[i]
            if amp == 0.0:
                continue
            # e^(-x) i_l(x). For x<1 use the regular positive Taylor expansion.
            a0 = -np.expm1(-2 * x) / (2 * x)
            v = 1 / y
            out[0, i] += amp * a0
            if x < 1.0:
                b = np.exp(-x)
                for l in range(1, 4):
                    b *= x / (2 * l + 1)
                    term = b
                    f = term
                    for j in range(1, 11):
                        term *= x * x / (2 * j * (2 * j + 2 * l + 1))
                        f += term
                    if l == 1:
                        p = 1 + v
                    elif l == 2:
                        p = 1 + v * (3 + 3 * v)
                    else:
                        p = 1 + v * (6 + v * (15 + 15 * v))
                    out[l, i] += (2 * l + 1) * amp * f * p
            else:
                a1 = (1 - a0) / x - a0
                # cosh(x) exp(-x) = 1 - x*a0
                a2 = a0 - 3 * a1 / x
                a3 = a1 - 5 * a2 / x
                out[1, i] += 3 * amp * a1 * (1 + v)
                out[2, i] += 5 * amp * a2 * (1 + v * (3 + 3 * v))
                out[3, i] += 7 * amp * a3 * (1 + v * (6 + v * (15 + 15 * v)))
    return out


def _photon(r, R, omega, order):
    """Uehling photon in Ha, t=cosh(u), no low-frequency expansion."""
    if abs(omega) >= 2 * C * C:
        raise ValueError("above free pair threshold")
    # u = -6 log(x), x in (0,1). The entire high-mass tail is transformed.
    x, w = roots_legendre(order)
    t = np.cosh(-6 * np.log((1 + x) * 0.5))
    weights = w * 6 / (1 + x)
    weights *= 2 * ALPHA / (3 * np.pi) * (1 + 0.5 / t**2) * (1 - 1 / t**2)
    return _yukawa(r, R, np.sqrt((2 * C * t) ** 2 - (omega / C) ** 2), weights)


def _coupled(a, b, j):
    ja, jb = pair.rpa.twoj(a), pair.rpa.twoj(b)
    m = min(ja, jb)
    for ma in range(-m, m + 1, 2):
        yield ma, -ma, clebsch_gordan(ja, ma, jb, -ma, 2 * j, 0)


@lru_cache(maxsize=128)
def _angular(a, b, c, d, j):
    """Couple the charge and Gaunt currents in the package CI phase."""
    ang = np.zeros((_RANK, 3, 3))
    for l in range(_RANK):
        ang[l, 0, 0] = pair._coefficient(a, b, c, d, j, l)
    for ma, mb, x in _coupled(a, b, j):
        for mc, md, y in _coupled(c, d, j):
            for l, xa, _, xb, _, v in breit_ci.gaunt_angular_terms(
                a, ma, b, mb, c, mc, d, md
            ):
                ang[l, 1 + (xa == "Q"), 1 + (xb == "Q")] += x * y * v.real
    ang.setflags(write=False)
    return ang


def _rho(a, c):
    """Rows are values, derivatives and negative-branch parts, then ρ,PQ,QP."""

    def prod(x, y):
        return np.array([x[0] * y[0] + x[1] * y[1], x[0] * y[1], x[1] * y[0]])

    return np.array(
        [prod(a[0], c[0]), *(prod(a[t], c[0]) + prod(a[0], c[t]) for t in (1, 2))]
    )


def _integrands(a, b, c, d, j, small, large, weights):
    ang = _angular(a[1], b[1], c[1], d[1], j)
    # The two triangular cells are disjoint, also for identical states.
    out = np.zeros((4, _RANK, len(weights)))
    for x, y in ((small, large), (large, small)):
        u = _rho(x[a], x[c])
        v = _rho(y[b], y[d])
        for l, i, h in zip(*np.nonzero(ang), strict=True):
            t = ang[l, i, h] * weights
            out[0, l] += t * u[0, i] * v[0, h]
            if i:
                out[3, l] += t * u[0, i] * v[0, h]
            out[1:3, l] += t * (u[1:, i] * v[0, h] + u[0, i] * v[1:, h])
    return out.reshape(4, -1)


@dataclass(frozen=True)
class ScreenedBlock:
    """Real shifts in Ha. Labels are ordered pairs of (principal n, kappa)."""

    labels: tuple
    exchange: np.ndarray
    perturbed: np.ndarray
    sea_part: np.ndarray
    derivative: np.ndarray
    photon: np.ndarray
    current_part: np.ndarray
    static_photon: np.ndarray

    @property
    def total(self):
        """Do not add the sea, current or static controls a second time."""
        return self.perturbed + self.derivative + self.photon


def _blocks(z, states, ws, radial, spectral):
    r, R, w = _radial_grid(z, radial)
    small = _sample(states, ws, r)
    large = _sample(states, ws, R)

    @lru_cache(maxsize=8)
    def kernels(gap):
        return tuple(
            v.ravel() for v in (*_free(r, R, gap), _photon(r, R, gap, spectral))
        )

    blocks = {}
    for n in (1, 2, 3):
        j = 0 if n == 1 else 1
        labels = ((CORE, CORE),) if not j else ((CORE, (n, 1)), (CORE, (n, -2)))
        mat = np.zeros((7, len(labels), len(labels)))
        for i, k in combinations_with_replacement(range(len(labels)), 2):
            a, b = labels[i]
            t, u = labels[k]
            norm = np.sqrt((1 + (a == b)) * (1 + (t == u)))
            phase = -((-1) ** (abs(t[1]) + abs(u[1]) - 1 - j))
            for c, d, sign in ((t, u, 1), (u, t, phase)):
                h, dh, sea, current = _integrands(a, b, c, d, j, small, large, w)
                sums = np.zeros(7)
                # Symmetrize the two energy routings for a mixing matrix.
                for l, m in ((a, c), (b, d)):
                    gap = states[l].energy - states[m].energy
                    dg = states[l].derivative - states[m].derivative
                    free, df, vp = kernels(abs(gap))
                    sums += np.array(
                        [
                            h @ free,
                            dh @ free,
                            sea @ free,
                            np.sign(gap) * dg * (h @ df),
                            h @ vp,
                            current @ vp,
                            h @ kernels(0.0)[2],
                        ]
                    )
                mat[:, i, k] += 0.5 * sign / norm * sums
            mat[:, k, i] = mat[:, i, k]
        blocks[n] = ScreenedBlock(labels, *mat)
    return blocks


def screened_vp(z, *, ns=140, radial=20, spectral=64, with_wk=False):
    """First-order-in-1/Z screened VP, by shell, in a point-nucleus Furry basis.

    The exchanged photon includes the one-loop Uehling insertion, all four
    currents, both transfers, no expansion in Zα. The external orbital
    correction uses point Uehling and optionally the FMN approximation to
    Wichmann–Kroll. No WK on the photon, no SE. Use as a separate diagram
    decomposition. The perturbed orbitals overlap the one-body VP effects
    of a correlated Hamiltonian and must not be added to an existing CI.

    The returned {1: 1s² (J=0), 2: 1s2p (J=1), 3: 1s3p (J=1)} contains
    signed CI-basis matrices. Each radial spinor has positive dominant P
    spline coefficient. The poles use the real part of the Feynman kernel.
    """
    if type(z) is not int or not 5 <= z <= 40:
        raise ValueError("integer Z in 5..40 required")
    if any(type(i) is not int for i in (ns, radial, spectral)) or not (
        80 <= ns <= 400 and 8 <= radial <= 40 and 16 <= spectral <= 256
    ):
        raise ValueError("outside tested quadrature or spline budget")
    if type(with_wk) is not bool:
        raise ValueError("specify whether FMN WK is included")
    states, ws = _bound(z, ns, with_wk=with_wk)
    return _blocks(z, states, ws, radial, spectral)
