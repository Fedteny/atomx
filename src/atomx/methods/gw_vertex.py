"""Finite-transfer variation of the closed-shell G0 Wc self-energy.

All energies are Hartree. The zero-temperature contour used here is valid
for both external frequencies strictly inside the DHF gap. Resolve every
magnetic substate, keeping the perturbation axial (delta m = 0). This is a
directional derivative along delta G0 = G0 D G0. A dressed optical response
would also require a solution of the two-particle equation. The reference
exchange and Hartree fields are held fixed, so only Wc contributes to the
electron-line insertion. Both W factors in W delta P W are full.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from atomx.angular.coefficients import ckm
from atomx.methods import rpa
from atomx.methods import spinor_gw as gw


@dataclass(frozen=True)
class AxialVertex:
    """External radial indices share the given doubled magnetic projection.

    Source is in the full magnetic basis ordered by (radial index, doubled m).
    The two insertion matrices have the units of source. The bare term is
    excluded from both. Sigma is the unvaried correlation matrix at z.
    """

    reference: gw.Reference
    radial: tuple[int, ...]
    two_m: int
    z: complex
    transfer: complex
    source: np.ndarray
    nodes: int
    sigma: np.ndarray
    line: np.ndarray
    screening: np.ndarray

    @property
    def correction(self):
        return self.line + self.screening


def labels(ref):
    """Magnetic indices for a finite spherical reference, including all m."""
    return tuple(
        (i, m)
        for i, (_, k) in enumerate(ref.keys)
        for m in range(1 - 2 * abs(k), 2 * abs(k), 2)
    )


def dipole(ref):
    """Length-form E1, q=0 in the Grant convention used by the spinor kernels."""
    raw = labels(ref)
    matrix = np.zeros((len(raw), len(raw)))
    radial = {}
    for a, (i, m) in enumerate(raw):
        for b, (j, n) in enumerate(raw):
            if m != n:
                continue
            factor = ckm(ref.keys[i][1], m, ref.keys[j][1], n, 1, 0)
            if factor:
                pair = min(i, j), max(i, j)
                if pair not in radial:
                    radial[pair] = rpa.radial_eL(
                        *ref.spinors[i], *ref.spinors[j], ref.cache.bsp_data
                    )
                matrix[a, b] = factor * radial[pair]
    return matrix


def _channels(m, two_m):
    return sorted({two_m - j for j in set(m)})


def _coulomb(ref, states, i, j, ell):
    """v[ij,kl] = <i l|v|j k> for the entire magnetic-transfer sector."""
    radial, orders, m = states
    a = np.fromiter(
        (
            ckm(
                int(orders[x]),
                int(m[x]),
                int(orders[y]),
                int(m[y]),
                ell,
                int(m[x] - m[y]),
            )
            for x, y in zip(i, j, strict=True)
        ),
        float,
    )
    idx = np.flatnonzero(a)
    if not len(idx):
        return None
    pairs, inverse = np.unique(
        np.column_stack((radial[i[idx]], radial[j[idx]])), axis=0, return_inverse=True
    )
    inverse = inverse.ravel()
    density = ref.density(pairs)
    field = gw._fields(density, ref.cache.get_coulomb_factors(ell))
    r = density @ field.T
    return idx, np.outer(a[idx], a[idx]) * r[np.ix_(inverse, inverse)]


def _bare(ref, states, i, j):
    result = np.zeros((len(i), len(i)))
    for ell in range(2 * max(map(abs, states[1]))):
        term = _coulomb(ref, states, i, j, ell)
        if term is not None:
            idx, values = term
            result[np.ix_(idx, idx)] += values
    if not np.allclose(result, result.T, rtol=0, atol=1e-10):
        raise ArithmeticError("nonsymmetric magnetic Coulomb block")
    return result


def _contour(nodes):
    if type(nodes) is not int or nodes < 2:
        raise ValueError("need at least two nodes per half-axis")
    x, w = np.polynomial.legendre.leggauss(nodes)
    for sign in (-1, 1):
        for t, weight in zip(x, w, strict=True):
            yield sign * 1j * (1 + t) / (1 - t), -weight / (np.pi * (1 - t) ** 2)


def _edges(i, j, source, occ, energy, transfer):
    """Sparse action of both insertions on the independent-particle bubble.

    B_ab = D_ab / (u - e_a + e_b). In pair space the variation equals
    ad_B P(v) - P(v+u) ad_B. Combine like-occupation denominators before
    division, retaining the degenerate limit and the static response.
    """
    result = []
    for x, y, sign in ((i, j, 1), (j, i, -1)):
        a, b = np.nonzero(y[:, None] == y[None, :])
        active = (occ[i[a]] != occ[j[a]]) | (occ[i[b]] != occ[j[b]])
        a, b = a[active], b[active]
        left, right = (x[a], x[b]) if sign == 1 else (x[b], x[a])
        d = sign * source[left, right]
        changed = occ[left] != occ[right]
        constant = d.astype(complex)
        constant[changed] /= transfer - energy[left[changed]] + energy[right[changed]]
        # Same-occupation terms use (f_j-f_i)/[(v-D_b)(v+u-D_a)].
        constant[~changed] *= occ[j[a[~changed]]] - occ[i[a[~changed]]]
        result.append((a, b, changed, constant))
    return tuple(np.concatenate(x) for x in zip(*result, strict=True))


def _propagator(v, rows, t, weights, gaps, nu):
    """Return rows of Wc and W via a solve on directed ph and hp pairs."""
    inv = np.diag((nu - gaps[t]) / weights[t]) - v[np.ix_(t, t)]
    corr = v[np.ix_(rows, t)] @ np.linalg.solve(inv, v[t])
    return corr, corr + v[rows]


def _variation(v, rows, t, weights, gaps, edges, u, nu):
    corr, w = _propagator(v, rows, t, weights, gaps, nu)
    shifted = w if u == 0 else _propagator(v, rows, t, weights, gaps, nu + u)[1]
    a, b, different, factor = edges
    denom = nu - gaps[b]
    after = nu + u - gaps[a]
    d = factor.copy()
    shift = weights[a[different]]
    # Shift can cancel a particular imaginary node. A pair with equal
    # occupations has zero bubble even at a coincident denominator.
    p = np.divide(
        shift, after[different], out=np.zeros_like(after[different]), where=shift != 0
    )
    d[different] *= weights[b[different]] / denom[different] - p
    same = ~different
    d[same] /= denom[same] * after[same]
    dp = csr_matrix((d, (a, b)), shape=v.shape)
    dw = shifted @ (dp @ w.T)
    return corr[:, rows], dw


def _states(ref):
    rad, m = np.array(labels(ref)).T
    orders = np.array([k for _, k in ref.keys])[rad]
    return rad, orders, m


def axial(ref, radial, two_m, z, transfer, source, *, nodes=48, max_pairs=1200):
    """Evaluate the two-time correlation vertex on the entire supplied space.

    z and z+transfer are the incoming and outgoing electron frequencies.
    No poles may cross the integration contour. Source is an axial matrix
    in labels(ref) order. max_pairs caps each dense magnetic pair sector
    before allocation and never removes a spinor. For finite test spaces.
    """
    z, u = complex(z), complex(transfer)
    e = ref.energies
    lo, hi = max(e[: ref.nocc]), min(e[ref.nocc :])
    if not all(np.isfinite(x) and lo < x.real < hi for x in (z, z + u)):
        raise ValueError("both electron frequencies must be inside the reference gap")
    states = _states(ref)
    ids, _, m = states
    occ = (ids < ref.nocc).astype(int)
    energy = e[ids]
    radial = tuple(radial)
    if (
        not radial
        or len(set(radial)) != len(radial)
        or type(two_m) is not int
        or any(type(x) is not int or x not in ids[m == two_m] for x in radial)
    ):
        raise ValueError("invalid external magnetic subspace")
    if type(max_pairs) is not int or max_pairs < 1:
        raise ValueError("invalid pair budget")
    if sum(int(x) ** 2 for x in np.unique(m, return_counts=True)[1]) > max_pairs:
        raise MemoryError("magnetic pair budget exceeded")
    source = np.array(source, dtype=complex, copy=True)
    if (
        source.shape != (len(ids), len(ids))
        or not np.isfinite(source).all()
        or np.any(source[m[:, None] != m[None, :]])
    ):
        raise ValueError("finite axial magnetic source required")
    ext = np.array([np.flatnonzero((ids == x) & (m == two_m))[0] for x in radial])
    n = len(ext)
    sigma, line, screening = np.zeros((3, n, n), complex)
    contour = tuple(_contour(nodes))
    for q in _channels(m, two_m):
        i, j = np.nonzero(m[:, None] - m[None, :] == q)
        weights = occ[j] - occ[i]
        gaps = energy[i] - energy[j]
        t = np.flatnonzero(weights)
        if not len(t):
            continue
        v = _bare(ref, states, i, j)
        ms = np.flatnonzero(m == two_m - q)
        rows = np.concatenate([np.flatnonzero(i == r) for r in ext])
        edges = _edges(i, j, source, occ, energy, u)
        d = source[np.ix_(ms, ms)]
        r = len(ms)
        for nu, c in contour:
            g = 1 / (z - nu - energy[ms])
            gu = 1 / (z + u - nu - energy[ms])
            dg = np.outer(gu, g) * d
            wc, dw = _variation(v, rows, t, weights, gaps, edges, u, nu)
            wc = wc.reshape(n, r, n, r)
            dw = dw.reshape(n, r, n, r)
            sigma += c * np.einsum("iaja,a->ij", wc, g)
            line += c * np.einsum("iajb,ab->ij", wc, dg)
            screening += c * np.einsum("iaja,a->ij", dw, g)
    if not np.isfinite([sigma, line, screening]).all():
        raise ArithmeticError("nonfinite contour integral")
    source.setflags(write=False)
    return AxialVertex(ref, radial, two_m, z, u, source, nodes, sigma, line, screening)
