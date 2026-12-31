"""Many-potential part of the 1s² vertex + reducible pair.

Point Coulomb field. Wick rotated loop in Feynman gauge, in electron
mass units. A partial-wave and frequency window diagnostic, no fitted
tails. The regularization and double reference pole are defined in
screened_vertex. No perturbed orbitals or complete self-energy here.
"""

from functools import lru_cache
from math import gamma, pi, sqrt
from numbers import Integral

import numpy as np
from numba import njit
from scipy.special import (
    eval_legendre,
    gammainc,
    gammaincc,
    ive,
    kve,
    roots_legendre,
    wrightomega,
)

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.recoupling import lj_from_kappa
from atomx.angular.spinor_harmonics import _Y
from atomx.constants import ALPHA, HARTREE_EV


def _omega(kappa, theta, phi):
    ell, j2 = lj_from_kappa(kappa)
    # The loop photon points along z. A Cartesian Dirac matrix changes
    # m by at most one. The other channels have exactly zero source.
    extent = min(3, j2)
    out = np.zeros((len(theta), extent + 1, 2), complex)
    for j, m in enumerate(range(-extent, extent + 1, 2)):
        for i, spin in enumerate((1, -1)):
            orb = m - spin
            if abs(orb) <= 2 * ell:
                out[:, j, i] = clebsch_gordan(2 * ell, orb, 1, spin, j2, m) * _Y(
                    ell, orb // 2, theta, phi
                )
    return out


@lru_cache(maxsize=64)
def _couplings(ell, zeta):
    """Source tensors, (2l+1)^2, metric, and the full singlet spin trace."""
    ct, w = roots_legendre(ell + 6)
    phi = np.tile(np.arange(10) * pi / 5, len(ct))
    wt = np.repeat(w, 10) * 2 * pi / 10
    z = np.repeat(ct, 10)
    theta = np.arccos(z)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    hats = np.stack(
        [np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), z], axis=1
    )
    spin = hats @ pauli.reshape(3, 4)
    spin = spin.reshape(-1, 2, 2)
    vector = spin[None] @ pauli[:, None] @ spin[None]
    # (sigma.r) tau.r - sigma.tau acting on active and spectator.
    field = (vector - pauli[:, None]) / 2
    singlet = np.array([[0, 1], [-1, 0]]) / sqrt(2)
    e = sqrt(1 - zeta * zeta)
    a, b = sqrt((1 + e) / 2), zeta / sqrt(2 * (1 + e))
    harmonic = wt * (2 * ell + 1) * eval_legendre(ell, z) / sqrt(4 * pi)
    result = []
    for charge in (True, False):
        ls = (ell,) if charge else ((ell - 1, ell + 1) if ell else (1,))
        harmonics = {}
        sources = {}
        for orbital in ls:
            for k in (orbital, -orbital - 1):
                if k == 0:
                    continue
                om = _omega(k, theta, phi)
                harmonics[k] = om
                scaled = om.conj() * harmonic[:, None, None]
                if charge:
                    f = scaled.sum(axis=0) @ singlet
                    sources[k] = np.stack([a * f, b * f])[None]
                else:
                    f = np.einsum("nms,insp->imp", scaled, pauli[:, None] @ spin[None])
                    g = np.einsum("nms,insp->imp", scaled, spin[None] @ pauli[:, None])
                    sources[k] = np.stack([b * f, -a * g], axis=1) @ singlet
        for k, source in sources.items():
            sign = 1 if charge else -1
            identity = np.einsum("iams,ibms->ab", source.conj(), source)
            for other, target in sources.items():
                if abs(k) > abs(other) or abs(other) - abs(k) > 1:
                    continue
                if abs(k) == abs(other) and k > other:
                    continue
                # W is a scalar + vector interaction in the spectator spin.
                v = np.einsum(
                    "n,nmt,jntu,nku->jmk",
                    wt,
                    harmonics[k].conj(),
                    field,
                    harmonics[other],
                    optimize=True,
                )
                pair = np.einsum(
                    "iams,jmk,jst,ibkt->ab",
                    source.conj(),
                    v,
                    pauli,
                    target,
                    optimize=True,
                )
                if np.max(abs(pair.imag)) > 1e-12:
                    raise ArithmeticError("complex spin trace")
                zero = np.zeros((2, 2))
                scalar = identity.real * sign if k == other else zero
                magnetic = pair.real * sign * (1 if k == other else 2)
                scalar.setflags(write=False)
                magnetic.setflags(write=False)
                result.append((k, other, scalar, magnetic))
    return tuple(result)


@njit(cache=True)
def _pair(k, zeta, energy, r):
    # Point Coulomb homogeneous spinors in the convention
    # (g Omega_k, i f sigma.r Omega_k), normalized at each step.
    n = len(r)
    regular = np.empty((n, 2), np.complex128)
    tail = np.empty_like(regular)
    left = np.ones(n)
    right = np.ones(n)
    s = sqrt(k * k - zeta * zeta)
    root = np.sqrt(1 - energy * energy)
    for flow in (1, -1):
        if flow == 1:
            out = regular
            scale = left
            i = 0
            a, b = (s - k, zeta) if k < 0 else (-zeta, k + s)
        else:
            out = tail
            scale = right
            i = n - 1
            a, b = 1 + energy, root
        length = sqrt(abs(a) ** 2 + abs(b) ** 2)
        out[i, 0], out[i, 1] = a / length, b / length
        for _ in range(1, n):
            step = r[i + flow] - r[i]
            steps = 1 + int(abs(step) * (1 + abs(energy)) * 3)
            step /= steps
            a, b = out[i, 0], out[i, 1]
            for j in range(steps):
                h = step / (r[i] + j * step)
                m = step * (-1 - energy)
                p = step * (-1 + energy)
                u, v = a, b
                old_u, old_v = 0j, 0j
                for order in range(12):
                    x = (h * (-(order + k) * u - zeta * v) + m * (v + h * old_v)) / (
                        order + 1
                    )
                    y = (h * ((k - order) * v + zeta * u) + p * (u + h * old_u)) / (
                        order + 1
                    )
                    old_u, old_v = u, v
                    u, v = x, y
                    a += u
                    b += v
            i += flow
            coeff = 1 / sqrt(abs(a) ** 2 + abs(b) ** 2)
            out[i, 0], out[i, 1] = a * coeff, b * coeff
            scale[i] = coeff
    w = regular[:, 0] * tail[:, 1] - regular[:, 1] * tail[:, 0]
    return regular, tail, left, right, w


@njit(cache=True)
def _cum(values, ratio):
    # Sixth-order closed-interval correction on a uniform mapped grid.
    # Ratios keep both evanescent modes bounded even for very large u*r.
    n = len(values)
    total = np.zeros_like(values)
    for i in range(1, n):
        if i < 3 or i > n - 3:
            step = (ratio[i] * values[i - 1] + values[i]) * 0.5
        else:
            center = values[i] + ratio[i] * values[i - 1]
            sides = (
                values[i + 1] / ratio[i + 1] + values[i - 2] * ratio[i] * ratio[i - 1]
            )
            outer = (
                values[i + 2] / (ratio[i + 1] * ratio[i + 2])
                + values[i - 3] * ratio[i] * ratio[i - 1] * ratio[i - 2]
            )
            step = (802 * center - 93 * sides + 11 * outer) / 1440
        total[i] = ratio[i] * total[i - 1] + step
    return total


@njit(cache=True)
def _propagate(first, second, photon, dr, g, scalar, magnetic, tc, tm):
    # Three ordered radial integrals, summed over both orientations
    # of the loop photon. The Green functions are complex symmetric:
    # the radial product has no conjugation on the Wick contour.
    a, b, la, lb, w = first
    c, d, lc, ld, v = second
    il, kr, ik = photon
    weight = ik * dr / (w * v)
    # These four transforms are identical for Coulomb and current
    # insertions, and both components of the opposite leg.
    left_a = np.empty_like(a)
    right_b = np.empty_like(b)
    left_c = np.empty_like(c)
    right_d = np.empty_like(d)
    for j in range(2):
        left_a[:, j] = _cum(a[:, j] * g * dr, la * il)
        right_b[:, j] = _cum((b[:, j] * g * dr)[::-1], (lb * kr)[::-1])[::-1]
        left_c[:, j] = _cum(c[:, j] * g * dr, lc * il)
        right_d[:, j] = _cum((d[:, j] * g * dr)[::-1], (ld * kr)[::-1])[::-1]
    total = 0j
    for typ in range(2):
        if typ == 0:
            field = scalar * dr
            trace = tc
        else:
            field = magnetic * dr
            trace = tm
        if np.all(trace == 0.0):
            continue
        inside = (a[:, 0] * c[:, typ] + a[:, 1] * c[:, 1 - typ]) * field
        center = (b[:, 0] * c[:, typ] + b[:, 1] * c[:, 1 - typ]) * (
            scalar if typ == 0 else magnetic
        )
        other = (a[:, 0] * d[:, typ] + a[:, 1] * d[:, 1 - typ]) * (
            scalar if typ == 0 else magnetic
        )
        outside = (b[:, 0] * d[:, typ] + b[:, 1] * d[:, 1 - typ]) * field
        first_z = _cum(inside, la * lc)
        last_z = _cum(outside[::-1], (lb * ld)[::-1])[::-1]
        for j in range(2):
            for k in range(2):
                partial = 0j
                for i in range(len(dr)):
                    left, right = left_a[i, j], right_b[i, j]
                    lhs, rhs = left_c[i, k], right_d[i, k]
                    part = (
                        left * rhs * center[i]
                        + right * lhs * other[i]
                        + g[i]
                        * (
                            first_z[i] * (b[i, j] * rhs + d[i, k] * right)
                            + last_z[i] * (a[i, j] * lhs + c[i, k] * left)
                        )
                    )
                    partial += weight[i] * part
                total += trace[j, k] * partial
    return total


def _yukawa(ell, omega, r):
    x = omega * r
    if ell >= 16:
        # For high l the individual Bessel functions underflow or
        # overflow near the origin even though the products are finite.
        # Use the normalized Frobenius series for small arguments, and
        # log ratios. The omitted K regular branch is O(x**(2*l+1)).
        from scipy.special import gammaln

        v = ell + 0.5
        tiny = x < 0.05
        t = x[tiny] ** 2 / 4

        def series(order):
            return np.log1p(
                t
                / (1 + order)
                * (1 + t / (2 * (2 + order)) * (1 + t / (3 * (3 + order))))
            )

        logs = v * np.log(x[tiny] / 2)
        li, lk = np.empty_like(r), np.empty_like(r)
        li[tiny] = logs - gammaln(v + 1) + series(v)
        lk[tiny] = -logs + gammaln(v) - np.log(2) + series(-v)
        arg = x[~tiny]
        li[~tiny] = np.log(ive(v, arg)) + arg
        lk[~tiny] = np.log(kve(v, arg)) - arg
        li -= 0.5 * np.log(r)
        lk -= 0.5 * np.log(r)
        return (
            np.r_[1.0, np.exp(-np.diff(li))],
            np.r_[np.exp(np.diff(lk)), 1.0],
            np.exp(li + lk),
        )
    i = ive(ell + 0.5, x) / np.sqrt(r)
    k = kve(ell + 0.5, x) / np.sqrt(r)
    decay = np.exp(-np.diff(x))
    return np.r_[1.0, i[:-1] / i[1:] * decay], np.r_[k[1:] / k[:-1] * decay, 1.0], i * k


def _radial(zeta, points, omega=0.0):
    e = sqrt(1 - zeta * zeta)
    # Integrate uniformly in log(r)+omega*r/24, bounding both the
    # near-origin relative spacing and the far-zone exponential rate.
    h = np.log(32e8) / (points - 1)
    scale = omega / 24
    lo, hi = 1e-8 / zeta, 32 / zeta
    extra = int(np.ceil(scale * (hi - lo) / h))
    x, h = np.linspace(
        np.log(lo) + scale * lo, np.log(hi) + scale * hi, points + extra, retstep=True
    )
    r = wrightomega(x + np.log(scale)) / scale if scale else np.exp(x)
    dr = r * h / (1 + scale * r)
    x = 2 * zeta * r
    g = (x**e) * np.exp(-x / 2) * sqrt(2 * zeta / gamma(2 * e + 1))
    rho = g**2
    vc = gammainc(2 * e + 1, x) / r + zeta / e * gammaincc(2 * e, x)
    vb = (
        zeta
        / 3
        * (
            (2 * e + 1) * gammainc(2 * e + 2, x) / (r * x)
            + x * 2 * zeta / (2 * e * (2 * e - 1)) * gammaincc(2 * e - 1, x)
        )
    )
    coul = dr @ (rho * vc)
    mag = 2 * zeta * (dr @ (rho * vb))
    return (r, dr, g, vc - coul - mag, vb), np.array([coul, mag])


def _spectrum(zeta, omega, radial, lmax, *, project=False):
    r, dr, g, scalar, magnetic = radial
    e = sqrt(1 - zeta * zeta)
    energy = e + 1j * omega
    result = np.zeros((lmax + 1, 2), complex)
    propagators = {}
    poles = np.zeros(2, complex)
    if project:
        spin = np.tile(
            [sqrt((1 + e) / 2), zeta / sqrt(2 * (1 + e))], (len(r), 1)
        ).astype(complex)
        reference = (
            spin,
            spin,
            np.r_[1, g[:-1] / g[1:]],
            np.r_[g[1:] / g[:-1], 1],
            -1j * omega / (g * g),
        )
    for ell in range(lmax + 1):
        kernel = _yukawa(ell, omega, r)
        for k, other, tc, tm in _couplings(ell, zeta):
            for col, pot in enumerate((zeta, 0.0)):
                for m in (k, other):
                    if (m, col) not in propagators:
                        propagators[m, col] = _pair(m, pot, energy, r)
                result[ell, col] += _propagate(
                    propagators[k, col],
                    propagators[other, col],
                    kernel,
                    dr,
                    g,
                    scalar,
                    magnetic,
                    tc,
                    tm,
                )
            if project and k == -1:
                factor = 2 if other == -1 else 1
                poles[ell] += factor * _propagate(
                    reference,
                    propagators[other, 0],
                    kernel,
                    dr,
                    g,
                    scalar,
                    magnetic,
                    tc,
                    tm,
                )
                if other == -1:
                    poles[ell] -= 2 * _propagate(
                        reference, reference, kernel, dr, g, scalar, magnetic, tc, tm
                    )
    return result, poles


def many_potential_1s2(z, *, points=1200, order=8, lmax=10, upper=16):
    """Bound-minus-free and single-pole diagnostics for point-nucleus 1s².

    The angular cutoff applies to the loop photon. Both signs of the full
    Dirac spectrum enter through the complex fundamental solutions.
    The frequency range ends at upper*Z*alpha in electron mass units.
    many_eV excludes the free and double-pole parts, includes the single
    pole and its contour residue. Do not count single_eV a second time.
    """
    from .screened_vertex import _hankel, _unit

    for n, lo, hi in ((z, 20, 100), (points, 700, 2500), (order, 5, 16), (lmax, 1, 40)):
        if not isinstance(n, Integral) or not lo <= n <= hi:
            raise ValueError(f"expected integer in [{lo},{hi}]")
    if not isinstance(upper, Integral) or upper not in (4, 8, 16, 32, 64, 128):
        raise ValueError("use a power of two from 4 to 128 times Z alpha")
    zeta = float(z) * ALPHA
    e = sqrt(1 - zeta * zeta)
    radial, tree = _radial(zeta, points)
    r, dr, g, scalar, magnetic = radial
    log_moment = (
        HARTREE_EV / pi * (dr @ (g * g * (scalar + 2 * zeta * magnetic) * np.log(r)))
    )
    # Half residue of 1/(-omega+i0). Only loop l=0,1 have a reference leg.
    residues = []
    double = []
    for omega in (0.001 * zeta * zeta, 0.0005 * zeta * zeta):
        raw, poles = _spectrum(zeta, omega, radial, 1, project=True)
        residues.append(-poles.imag * omega * HARTREE_EV)
        double.append(-raw[:, 0].real * omega**2)
    residue = (4 * residues[1] - residues[0]) / 3
    singular = (4 * double[1] - double[0]) / 3
    x, w = _unit(200)
    p = zeta * x / (1 - x)
    weights = zeta * w / (1 - x) ** 2
    rho = np.array([_hankel(2 * e, k / (2 * zeta))[1] for k in p]) ** 2 * weights
    x, w = _unit(order)
    parts = np.zeros(lmax + 1)
    single = np.zeros(2)
    parts[:2] = residue
    single[:] = residue
    windows = []
    left = 0.0
    for stop in (zeta / 4, zeta, 1.5, 4, 8, 16, 32, 64, 128):
        right = stop * zeta
        for omega, weight in zip(
            (right - left) * x + left, (right - left) * w, strict=True
        ):
            grid, _ = _radial(zeta, points, omega)
            spec, poles = _spectrum(zeta, omega, grid, lmax, project=True)
            integrand = spec[:, 0].real - spec[:, 1].real
            # Remove the entire reference pair with the same Yukawa kernel.
            integrand[1] += (
                16
                / (3 * pi)
                * tree[1]
                * zeta**2
                * (rho @ (p * p / (p * p + omega * omega)))
                / omega**2
            )
            parts -= 2 * HARTREE_EV / pi * weight * integrand
            single -= 2 * HARTREE_EV / pi * weight * poles.real
        windows.append(
            dict(limit_mc2=right, partial_eV=parts.tolist(), single_eV=single.tolist())
        )
        left = right
        if stop == upper:
            break
    if not np.isfinite(parts).all() or not np.isfinite(single).all():
        raise ArithmeticError("nonfinite radial integrals")
    return dict(
        z=int(z),
        points=int(points),
        order=int(order),
        lmax=int(lmax),
        upper=int(upper),
        windows=windows,
        residue_eV=residue.tolist(),
        singular=singular.tolist(),
        expected_singular=[0.0, 4 * tree[1] ** 2 / 3],
        tree_cross_eV=(tree * HARTREE_EV / ALPHA).tolist(),
        log_moment_eV=log_moment,
        single_eV=single.sum(),
        many_eV=parts.sum(),
    )
