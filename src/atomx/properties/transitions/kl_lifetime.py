"""Radiative decay with signed CI amplitudes and shared final states.

An entry of D is the signed square root of hbar A, in sqrt(eV).
Add D†D only across orthogonal channels, such as different final J or
photon multipoles after angular integration. Initial levels feeding the
same final channels have a generally non-diagonal radiative width.
"""

from collections import defaultdict
from functools import cache
from math import prod

import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.sparse import coo_matrix

from atomx.angular.wigner import wigner_3j
from atomx.properties.transitions.angular import angular_eL, angular_mL
from atomx.properties.transitions.kl_satellites import _minors


def expand(signatures):
    """Signed spectator-minor index for an orthonormal fixed-J CSF block."""
    if not signatures:
        raise ValueError("empty CSF block")
    j = signatures[0].total_J2
    n = sum(x[2] for x in signatures[0].pattern)
    if any(s.total_J2 != j or sum(x[2] for x in s.pattern) != n for s in signatures):
        raise ValueError("mixed J or electron counts")
    keys = tuple(sorted({(a, k) for s in signatures for a, k, _ in s.pattern}))
    return j, n, *_minors(signatures, keys)


def multipoles(bra, ket, modes, overlap):
    """Generalized Slater-Condon coefficients between independent orbital sets.

    Reuse signed spectator minors across photon ranks. The overlap callback
    supplies real radial overlaps for matching kappas. Spinor phases follow
    csf_magnetic_vector. Only radial multipole integrals are still needed.
    """
    jf, nf, cf, bf = bra
    ji, ni, ci, bi = ket
    if nf != ni or not modes or len(set(modes)) != len(modes):
        raise ValueError("require matching N and distinct multipoles")
    q = jf - ji
    denominators = {}
    for mode in modes:
        if len(mode) != 2 or mode[0] not in "EM" or mode[1] not in "123456789":
            raise ValueError("invalid photon multipole")
        rank = int(mode[1])
        norm = wigner_3j(jf, 2 * rank, ji, -jf, q, ji)
        if not norm:
            raise ValueError("forbidden J triangle")
        denominators[mode] = norm

    @cache
    def angular(kf, mf, ki, mi):
        jf2, ji2 = 2 * abs(kf) - 1, 2 * abs(ki) - 1
        choices = []
        for mode, norm in denominators.items():
            rank = int(mode[1])
            element = angular_eL if mode[0] == "E" else angular_mL
            coefficient = (
                (-1) ** ((jf2 - mf) // 2)
                * wigner_3j(jf2, 2 * rank, ji2, -mf, q, mi)
                * element(ki, kf, rank)
                / norm
            )
            if coefficient:
                choices.append((mode, coefficient))
        return choices

    @cache
    def block(a, b):
        m = np.asarray([[overlap(x, y) for y in b] for x in a])
        if not np.isrealobj(m) or not np.isfinite(m).all():
            raise ValueError("require real finite overlaps")
        return np.linalg.det(m)

    entries = defaultdict(list)
    for label, final in bf.items():
        initial = bi.get(label, ())
        for f, a, mf, sf, rf in final:
            for i, b, mi, si, ri in initial:
                choices = angular(a[1], mf, b[1], mi)
                if choices:
                    minor = (
                        sf * si * prod(block(x, y) for x, y in zip(rf, ri, strict=True))
                    )
                    for mode, c in choices:
                        entries[mode, a, b].append((f, i, c * minor))
    result = {k: {} for k in modes}
    for (mode, a, b), rows in entries.items():
        f, i, x = zip(*rows, strict=True)
        m = coo_matrix((x, (f, i)), shape=(len(cf), len(ci)))
        result[mode][a, b] = cf.T @ (m @ ci)
    return result


def _matrix(w, n, positive=False):
    if (
        w.shape != (n, n)
        or not np.isfinite(w).all()
        or not np.allclose(w, w.T.conj(), rtol=0, atol=1e-12)
    ):
        raise ValueError("expected finite Hermitian matrix")
    low = np.linalg.eigvalsh(w)[0]
    if low < -1e-12 or (positive and low <= 0):
        raise ValueError("invalid width or population")


def decay(energies, width):
    """Generator Γ/2 + i E in a common eV reference. Lower states may be stable."""
    e, w = np.asarray(energies), np.asarray(width)
    if e.ndim != 1 or not len(e) or not np.isrealobj(e) or not np.isfinite(e).all():
        raise ValueError("expected real energies")
    _matrix(w, len(e))
    return w / 2 + 1j * np.diag(e)


def integrated_population(upper, width, initial):
    """Return X = ∫ exp(-Bt) ρ exp(-B†t) dt, with t in inverse eV.

    The integral retains upper-state interference. Conservation requires
    Tr(ΓX)=1, including radiation and all other losses in Γ.
    """
    w, rho = np.asarray(width), np.asarray(initial)
    b = decay(upper, w)
    _matrix(w, len(b), positive=True)
    _matrix(rho, len(b))
    if abs(np.trace(rho) - 1) > 1e-10:
        raise ValueError("normalize the initial density")
    b = b - 1j * np.mean(upper) * np.eye(len(b))
    x = solve_continuous_lyapunov(b, rho)
    if (
        np.max(abs(b @ x + x @ b.T.conj() - rho)) > 1e-8
        or abs(np.trace(w @ x) - 1) > 1e-8
    ):
        raise ArithmeticError("lifetime balance failed")
    x = (x + x.T.conj()) / 2
    _matrix(x, len(b))
    return x


def poles(upper, lower, x, dipole):
    """Retarded photon poles and residues for two coupled decay generators.

    Upper and lower are outputs of decay(), x is integrated_population().
    At photon energy w the density is -Im(sum(residue/(w-pole)))/π.
    Nonpositive-frequency transitions must have zero bare amplitudes.
    """
    a, b, d = map(np.asarray, (upper, lower, dipole))
    if (
        a.ndim != 2
        or b.ndim != 2
        or d.shape != (len(b), len(a))
        or not np.isfinite(d).all()
    ):
        raise ValueError("expected finite final-by-initial radiative matrix")
    _matrix(a + a.T.conj(), len(a), positive=True)
    _matrix(b + b.T.conj(), len(b))
    _matrix(np.asarray(x), len(a))
    if np.any(d[np.diag(b).imag[:, None] >= np.diag(a).imag[None, :]]):
        raise ValueError("non-emissive transition has a nonzero amplitude")

    def eigen(h):
        center = np.mean(np.diag(h).imag)
        e, u = np.linalg.eig(-1j * h - center * np.eye(len(h)))
        if not np.linalg.cond(u) < 1e8:
            raise ArithmeticError("defective poles")
        return e + center, u, np.linalg.inv(u)

    u, p, ip = eigen(a)
    f, q, iq = eigen(b)
    z = u[None, :] - f[:, None].conj()
    r = (q.T.conj() @ d @ p) * (ip @ x @ d.T.conj() @ iq.T.conj()).T
    if (
        not np.isfinite(r).all()
        or not np.all(z.imag < 0)
        or not np.isclose(r.sum(), np.trace(d @ x @ d.T.conj()), atol=1e-12, rtol=1e-9)
    ):
        raise ArithmeticError("retarded area identity failed")
    return z, r
