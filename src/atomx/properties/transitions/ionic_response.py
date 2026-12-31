"""Frozen-target two-hole ladder with a neutral outgoing Dirac electron.

Inputs are real dual columns in the same metric as OpenBlock. The residual
ion is dynamic in the projected two-hole space. There is no electron-ion
polarization or relaxation of the spectator orbitals here.
"""

from itertools import combinations_with_replacement

import numpy as np
from scipy.special import kve

from atomx.constants import C_SQ, C
from atomx.methods import compact_poles as cp
from atomx.properties.transitions import open_poles as op

mb = cp.mbpt


def allowed(b, c, same):
    """Twice total angular momentum of one antisymmetric pair."""
    u, v = map(mb.twoj_of_kappa, (b, c))
    if same and b != c:
        raise ValueError("equivalent holes need the same kappa")
    return range(abs(u - v), u + v + 1, 4 if same else 2)


def pair_elements(b, c, h, k, d, x, same, ket_same=False):
    """J-resolved normalized antisymmetric matrix elements, scalar or radial."""
    if ket_same and h != k:
        raise ValueError("invalid equivalent ket")
    tb, tc, th, tr = map(mb.twoj_of_kappa, (b, c, h, k))
    direct = {
        r: v * mb.reduced_C_jj(b, h, r) * mb.reduced_C_jj(c, k, r) for r, v in d.items()
    }
    exchange = {
        r: v * mb.reduced_C_jj(b, k, r) * mb.reduced_C_jj(c, h, r) for r, v in x.items()
    }
    out = {}
    norm = np.sqrt((1 + same) * (1 + ket_same))
    for j in allowed(b, c, same):
        if j in allowed(h, k, ket_same):
            a = mb._recouple_table(tb, tc, th, tr, j, direct)
            y = mb._recouple_table(tb, tc, tr, th, j, exchange)
            out[j] = (a - (-1) ** ((th + tr - j) // 2) * y) / norm
    return out


def ion(shells, cache):
    """V in coupled two-hole coordinates. No neutral one-body terms in V."""
    labels = tuple(shells)
    pairs = list(combinations_with_replacement(labels, 2))
    ranks = mb._allowed_k_range
    radial = {}
    for a, b in pairs:
        u, v = shells[a], shells[b]
        for k in ranks(u.k, v.k):
            p, q = cp._potential(u, v, k, cache)
            rows = [(c, d) for c, d in pairs if k in ranks(shells[c].k, shells[d].k)]
            pp = p @ np.column_stack([x.p for x in shells.values()])
            qq = q @ np.column_stack([x.q for x in shells.values()])
            for c, d in rows:
                z = labels.index(d)
                radial[a, b, c, d, k] = shells[c].p @ pp[:, z] + shells[c].q @ qq[:, z]

    def table(a, b, c, d):
        return {
            j: radial[
                tuple(
                    sorted((a, c), key=labels.index) + sorted((b, d), key=labels.index)
                )
                + (j,)
            ]
            for j in ranks(shells[a].k, shells[c].k)
            if j in ranks(shells[b].k, shells[d].k)
        }

    blocks = {}
    for a, b in pairs:
        u, v = shells[a].k, shells[b].k
        parity = (mb.l_of_kappa(u) + mb.l_of_kappa(v)) % 2
        for j in allowed(u, v, a == b):
            blocks.setdefault((j, parity), []).append((a, b))
    out = {}
    for sym, states in blocks.items():
        j, _ = sym
        matrix = np.empty((len(states),) * 2)
        for i, (a, b) in enumerate(states):
            for l, (c, d) in enumerate(states):
                entries = pair_elements(
                    *(shells[q].k for q in (a, b, c, d)),
                    table(a, b, c, d),
                    table(a, b, d, c),
                    a == b,
                    c == d,
                )
                matrix[i, l] = entries[j]
        err = float(np.max(abs(matrix - matrix.T)))
        if not err < 1e-9 or np.linalg.eigvalsh(matrix)[0] < -1e-10:
            raise ArithmeticError(
                "Coulomb matrix must be Hermitian positive semidefinite"
            )
        out[sym] = states, (matrix + matrix.T) * 0.5, err
    return out


def flux(t, k, radius):
    """cQ/P - k/(2R) for the outgoing or exponentially decaying solution."""
    if not np.isfinite(t) or not t > -C_SQ or t == 0:
        raise ValueError("unresolved continuum threshold")
    if t > 0:
        p, q = op.dirac_coulomb_outgoing(t, k, 0, radius)
        ratio = C * q / p
    else:
        ell = mb.l_of_kappa(k)
        decay = np.sqrt(-t * (2 + t / C_SQ))
        x = decay * radius
        ratio = (
            -decay * kve(ell + 0.5 - np.sign(k), x) / kve(ell + 0.5, x) / (2 + t / C_SQ)
        )
    return ratio - k / (2 * radius)


def response(block, t, amps):
    """Trace and width per eigenchannel. Columns are already in the S eigenbasis.

    Signed factors are retained through the mixing. Sequester the nearest
    root before performing the rank-one surface update, as in OpenBlock.
    """
    e = block.energies
    if (
        t.ndim != 1
        or not t.size
        or amps.shape != (e.size, t.size)
        or not np.isrealobj(amps)
        or not np.isrealobj(t)
        or not np.isfinite(amps).all()
    ):
        raise ValueError("invalid spectral columns")
    f = np.array([flux(x, block.kappa, block.radius) for x in t])
    d = e[:, None] - t
    m = np.argmin(abs(d), axis=0)
    j = np.arange(t.size)
    g = d[m, j]
    d[m, j] = np.inf
    sea = e < -1.5 * C_SQ
    if np.any(sea[m]) or np.any(d == 0):
        raise ArithmeticError("ambiguous nearest root")
    inv = 1 / d
    u = block.surface
    a = amps[m, j]
    b = np.einsum("i,ij,ij->j", u, inv, amps)
    z = 1 - f * ((u * u) @ inv)
    den = g * z - f * u[m] ** 2
    if np.any(abs(den) < 1e-14):
        raise ArithmeticError("unresolved bound pole")
    inv[sea] = 0
    y = (
        np.einsum("ij,ij,ij->j", inv, amps, amps)
        + (z * a * a + f * (2 * u[m] * b * a + g * b * b)) / den
    )
    width = 2 * f.imag * abs((g * b + u[m] * a) / den) ** 2
    if (
        not np.allclose(2 * y.imag, width, atol=1e-10, rtol=1e-10)
        or np.any(width < 0)
        or not np.isfinite(y).all()
        or not np.isfinite(width).all()
    ):
        raise ArithmeticError("flux mismatch")
    return np.column_stack((y.real, width))


def rotate(free, interaction):
    """Release-energy matrix, not residual-ion energy. Repulsion lowers release."""
    if (
        free.ndim != 1
        or free.size == 0
        or interaction.shape != (free.size, free.size)
        or not np.isrealobj(interaction)
        or not np.isrealobj(free)
        or not np.max(abs(interaction - interaction.T)) < 1e-10
    ):
        raise ValueError("incompatible two-hole blocks")
    h = np.diag(free) - interaction
    d, v = np.linalg.eigh(h)
    residual = float(np.max(abs(h @ v - v * d)))
    if not residual < 1e-9 or not np.max(abs(v.T @ v - np.eye(len(d)))) < 1e-10:
        raise ArithmeticError("target residual")
    return d, v, residual
