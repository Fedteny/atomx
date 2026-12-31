"""Signed E1 contraction and retarded spectra for resolved core-hole multiplets.

The two CI orbital sets may differ. The line-shape calculation assumes
independently populated upper poles, a real symmetric lower Hamiltonian
in its eigenbasis, and energy-independent positive Auger width matrices.
"""

from collections import defaultdict
from functools import cache
from itertools import groupby
from math import prod

import numpy as np
from scipy.sparse import coo_matrix

from atomx.angular.csf_hamiltonian import csf_magnetic_vector
from atomx.angular.wigner import wigner_3j
from atomx.properties.transitions.angular import angular_eL


def _minors(states, keys):
    """Expand each distinct M=J determinant just once across the CSF columns."""
    spinors = [(k, m, n) for n, k in keys for m in range(1 - 2 * abs(k), 2 * abs(k), 2)]
    records = []
    masks = {}
    for column, state in enumerate(states):
        for mask, amp in csf_magnetic_vector(state, state.total_J2, keys):
            records.append((masks.setdefault(mask, len(masks)), column, amp))
    c = np.zeros((len(masks), len(states)))
    for i, j, x in records:
        c[i, j] = x
    if not np.max(abs(c.T @ c - np.eye(len(states)))) < 1e-9:
        raise ValueError("nonorthogonal CSFs in one expansion")
    buckets = defaultdict(list)
    for mask, row in masks.items():
        occupied = [a for i, a in enumerate(spinors) if mask & (1 << i)]
        for slot, (k, m, n) in enumerate(occupied):
            rest = occupied[:slot] + occupied[slot + 1 :]
            # Removing a spinor contributes (-1)^slot. Grouping the spectators
            # on each side of the minor induces a second permutation sign.
            inversions = sum(b > a for i, a in enumerate(rest) for b in rest[:i])
            groups = [
                (km, tuple((s[2], s[0]) for s in block))
                for km, block in groupby(sorted(rest), key=lambda s: s[:2])
            ]
            label = tuple((km, len(block)) for km, block in groups)
            radial = tuple(block for km, block in groups)
            sign = (-1) ** (slot + inversions)
            buckets[label].append((row, (n, k), m, sign, radial))
    return c, buckets


def e1_coefficients(bra, ket, overlap):
    """Map (destination, source) orbital keys to signed reduced E1 matrices.

    Each list contains CSF signatures of fixed J, in its own orthonormal
    orbital basis. The real radial metric overlap(a,b) is queried for matching
    kappas only. Coefficients include the reduced angular C, leaving only
    the signed-frequency radial integral to be supplied. No inverses of
    spectator matrices are needed, even at vanishing determinant overlaps.
    """
    if not bra or not ket:
        raise ValueError("empty CSF space")
    jf, ji = bra[0].total_J2, ket[0].total_J2
    all_states = [*bra, *ket]
    if (
        any(s.total_J2 != jf for s in bra)
        or any(s.total_J2 != ji for s in ket)
        or len({sum(x[2] for x in s.pattern) for s in all_states}) != 1
    ):
        raise ValueError("require fixed J blocks and matching electron counts")
    q = jf - ji
    denom = wigner_3j(jf, 2, ji, -jf, q, ji)
    if not denom:
        return {}
    keys = tuple(sorted({(n, k) for state in all_states for n, k, _ in state.pattern}))
    cf, bf = _minors(bra, keys)
    ci, bi = _minors(ket, keys)

    @cache
    def block(a, b):
        metric = np.array([[overlap(f, i) for i in b] for f in a], dtype=float)
        if not np.isfinite(metric).all():
            raise ValueError("nonfinite orbital overlap")
        return np.linalg.det(metric)

    @cache
    def angular(kf, mf, ki, mi):
        jf2, ji2 = 2 * abs(kf) - 1, 2 * abs(ki) - 1
        return (
            angular_eL(ki, kf, 1)
            * (-1) ** ((jf2 - mf) // 2)
            * wigner_3j(jf2, 2, ji2, -mf, q, mi)
            / denom
        )

    terms = defaultdict(list)
    for label, final in bf.items():
        for f, a, mf, sf, rf in final:
            for i, b, mi, si, ri in bi.get(label, ()):
                factor = angular(a[1], mf, b[1], mi)
                if factor:
                    minor = prod(block(x, y) for x, y in zip(rf, ri, strict=True))
                    terms[a, b].append((f, i, sf * si * factor * minor))
    out = {}
    for pair, rows in terms.items():
        f, i, values = zip(*rows, strict=True)
        mat = coo_matrix((values, (f, i)), shape=(len(cf), len(ci)))
        out[pair] = cf.T @ (mat @ ci)
    return out


def emission_poles(upper, lower, gamma_upper, gamma_lower, amplitudes):
    """Complex photon poles and residues for a constant-width resolvent.

    Energies and widths in eV. The real matrix amplitudes[lower,upper]
    includes the square roots of preparation and radiative factors.
    The spectral density is -Im sum residue/(photon_eV-pole)/pi.
    Off-diagonal lower widths are retained, giving complex residues.
    Raises on a defective resolvent rather than dropping interference.
    """
    if any(
        np.iscomplexobj(x) for x in (upper, lower, gamma_upper, gamma_lower, amplitudes)
    ):
        raise ValueError("real state basis required")
    u, f, g, w, d = (
        np.asarray(x, float)
        for x in (upper, lower, gamma_upper, gamma_lower, amplitudes)
    )
    if (
        u.ndim != 1
        or f.ndim != 1
        or not len(f)
        or not len(u)
        or g.shape != u.shape
        or w.shape != (len(f), len(f))
        or d.shape != (len(f), len(u))
        or any(not np.isfinite(x).all() for x in (u, f, g, w, d))
        or min(u) <= max(f)
        or min(g) <= 0
        or not np.allclose(w, w.T, atol=1e-12, rtol=0)
        or min(np.linalg.eigvalsh(w)) <= 0
    ):
        raise ValueError("expected finite emission energies and positive widths")
    e, r = np.linalg.eig(np.diag(f) + 0.5j * w)
    if not np.linalg.cond(r) < 1e8:
        raise ArithmeticError("ill-conditioned lower poles")
    pole = u[None, :] - 0.5j * g[None, :] - e[:, None]
    residue = (r.T @ d) * np.linalg.solve(r, d)
    if np.any(pole.imag >= 0) or not np.allclose(
        np.sum(residue, axis=0), np.sum(d * d, axis=0), rtol=1e-9, atol=1e-12
    ):
        raise ArithmeticError("retarded pole or area identity failed")
    return pole, residue


def density(photon_eV, poles, residues):
    """Evaluate the retarded emission density, retaining dispersive terms."""
    x = np.asarray(photon_eV, float)
    z = np.ravel(poles)
    r = np.ravel(residues)
    if (
        np.shape(poles) != np.shape(residues)
        or not len(z)
        or not np.isfinite(x).all()
        or not np.isfinite(r).all()
        or not np.isfinite(z).all()
        or np.any(z.imag >= 0)
    ):
        raise ValueError("require matching retarded poles and finite inputs")
    y = np.empty(x.size)
    for i in range(0, x.size, 96):
        grid = x.ravel()[i : i + 96, None]
        y[i : i + 96] = -(r / (grid - z)).sum(axis=1).imag / np.pi
    return y.reshape(x.shape)
