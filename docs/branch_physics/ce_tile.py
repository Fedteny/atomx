"""Exact D2 response from one source sector at a time.

The Gram sector of (pr|qs) differs from the target sector of (pq,rs).
One source contributes both exchange permutations in the scalar sector
but just one signed permutation in each allowed vector block. Keep the
four triangular targets across all iterations and release each full
Gram matrix before computing the next. Energies in atomic units.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numba import njit

from docs.branch_physics import ce_batch, ce_ground


def _budget(n, na, nf, sizes):
    """Peak large-array budget, including AO factors and raw and whitened bath."""
    pairs = n * (n + 1) // 2
    largest = int(max(sizes))
    kernels = sum(int(s) * (int(s) + 1) // 2 for s in sizes)
    resident = pairs * (na + 2 * nf)
    # Transform DF/bath factors in 32-row tiles, then rotate one sector.
    # Reserve for both the filtered and unfiltered panels and for QR.
    transform = (na + nf + 128) * pairs + 2 * largest * na + 6 * na**2
    assemble = largest * (na + nf) + kernels + largest**2
    estimate = 8 * (resident + max(transform, assemble) + 512 * n**2)
    if estimate > 5 * 1024**3:
        raise MemoryError("blocked response workspace exceeds 5 GiB")
    return estimate


def _pairs(c, source, rows, i, j):
    """Transform tiled lower triangle into grouped real pair coordinates."""
    from pyscf import lib

    a = np.empty((rows, len(i)))
    start = 0
    for block in source:
        if block.shape[1] != len(i) or np.iscomplexobj(block):
            raise ValueError("expected packed real AO operator")
        size = len(block)
        b = c.T @ lib.unpack_tril(np.ascontiguousarray(block)) @ c
        a[start : start + size] = b[:, i, j]
        start += size
    if start != rows or not np.isfinite(a).all():
        raise ValueError("invalid auxiliary operators")
    return a


def _operators(mf, c, bath, i, j, groups):
    """Verify the full transformed factors before discarding forbidden blocks."""
    t, sym, error = ce_batch._rotation(mf.with_df.auxmol)
    na = mf.with_df.get_naoaux()
    if len(t) != na:
        raise ValueError("require full-rank Cholesky density fitting")
    df = _pairs(c, mf.with_df.loop(blksize=32), na, i, j)
    leak2 = 0.0
    factors = []
    for k, sl in enumerate(groups):
        block = t @ df[:, sl]
        leak2 += np.linalg.norm(block[sym != k]) ** 2
        factors.append(block[sym == k])
        del block
    del df
    leak = np.sqrt(leak2)
    if not leak < 1.0e-8:
        raise ValueError("DF factors violate D2 symmetry")
    split = groups[0].stop
    off = 0.0
    if len(bath):
        source = (bath[k : k + 32] for k in range(0, len(bath), 32))
        b = _pairs(c, source, len(bath), i, j)
        fields = b[:, :split].copy()
        r = np.linalg.qr(fields.T, mode="r")
        off = np.linalg.norm(r @ b[:, split:])
        if not off < 1.0e-9:
            raise ValueError("polarization response breaks D2 symmetry")
    else:
        fields = np.empty((0, split))
    return (
        factors,
        fields,
        dict(rotation_error=error, df_forbidden=float(leak), bath_forbidden=float(off)),
    )


class _Map(ce_ground._PackedMap):
    """The same packed storage as the SVP path, assembled incrementally."""

    def __init__(self, n):
        self.n = n
        self.data = np.zeros(n * (n + 1) // 2)


@njit(cache=True)
def _exchange(target, src, out, i, j, edges, labels, index, gram):
    """Transfer (pr|qs) and (ps|qr), visiting only contributing subblocks.

    Each target pair is in descending orbital order. For target != 0,
    r and s carry distinct labels, so the larger of the two fixes the
    contiguous r range. Exchanging labels changes the spin-vector sign.
    The two distinct-pair sqrt(2) factors cancel the exchange half here.
    """
    for a in range(len(i)):
        p, q = i[a], j[a]
        u = labels[p] ^ src
        v = labels[q] ^ src
        start = a * (a + 1) // 2
        label = max(u, v)
        lo = edges[label]
        hi = min(edges[label + 1], a + 1)
        if target == 0:
            w = 1 / np.sqrt(2.0) if p == q else 1.0
            for b in range(lo, hi):
                r, s = i[b], j[b]
                h = gram[index[p, r], index[q, s]] + gram[index[q, r], index[p, s]]
                out[start + b] = -(w / np.sqrt(2.0) if r == s else w) * h
        elif u > v:
            for b in range(lo, hi):
                r, s = i[b], j[b]
                out[start + b] -= gram[index[p, r], index[q, s]]
        else:
            for b in range(lo, hi):
                r, s = i[b], j[b]
                out[start + b] += gram[index[q, r], index[p, s]]


@njit(cache=True)
def _direct(gram, weight, out):
    for a in range(len(weight)):
        start = a * (a + 1) // 2
        for b in range(a + 1):
            out[start + b] += 2 * weight[a] * gram[a, b] * weight[b]


def _assemble(labels, i, j, groups, factors):
    index = np.empty((len(labels), len(labels)), dtype=np.int32)
    limits = []
    kernels = []
    for sl in groups:
        p, q = i[sl], j[sl]
        index[p, q] = index[q, p] = np.arange(len(p))
        limits.append(labels[p].searchsorted(np.arange(5)))
        kernels.append(_Map(len(p)))
    # Scalar direct contribution must follow all scalar exchange writes.
    for source in (1, 2, 3, 0):
        columns = factors[source]
        gram = columns.T @ columns
        for k, sl in enumerate(groups):
            _exchange(
                k, source, kernels[k].data, i[sl], j[sl], limits[k], labels, index, gram
            )
        if source == 0:
            weights = np.where(i[groups[0]] == j[groups[0]], 1.0, np.sqrt(2.0))
            _direct(gram, weights, kernels[0].data)
        del gram
    return kernels


class _Frame(ce_ground._Frame):
    """Orthonormal D2 scalar and spinor maps on exactly the same AO space."""

    def __init__(self, mf, basis, bath):
        start = perf_counter()
        self.c, self.sc, self.labels = basis
        labels = self.labels
        n = len(labels)
        if not np.array_equal(np.unique(labels), np.arange(4)) or np.any(
            np.diff(labels) < 0
        ):
            raise ValueError("require ordered D2 orbital sectors")
        self.nocc = mf.mol.nelectron // 2
        x, y = np.tril_indices(n)
        g = labels[x] ^ labels[y]
        order = np.lexsort((y, x, labels[y], labels[x], g))
        i, j, g = x[order], y[order], g[order]
        self.i, self.j = i, j
        count = np.bincount(g)
        estimate = _budget(n, mf.with_df.get_naoaux(), len(bath), count)
        u = ce_batch._gauges()
        pair = u[labels[i]] @ u[labels[j]].conj().transpose(0, 2, 1)
        phase = np.einsum("pij,pij->p", pair, u[g].conj()).real * 0.5
        if not np.allclose(abs(phase), 1, atol=1.0e-12, rtol=0):
            raise ArithmeticError("invalid spin symmetry")
        self.weights = np.where(i == j, 1.0, np.sqrt(2.0)) * np.sign(phase)
        self.groups = [
            slice(g.searchsorted(k), g.searchsorted(k + 1)) for k in range(4)
        ]
        factors, fields, self.report = _operators(mf, self.c, bath, i, j, self.groups)
        t = perf_counter()
        self.fields = fields * self.weights[None, self.groups[0]]
        self.kernels = _assemble(labels, i, j, self.groups, factors)
        self.off = labels[:, None] != labels
        self.report.update(
            workspace_bytes=estimate,
            kernel_bytes=sum(op.data.nbytes for op in self.kernels),
            max_gram_bytes=8 * int(max(count)) ** 2,
            sector_sizes=count.tolist(),
            transform_s=t - start,
            build_s=perf_counter() - start,
        )


def solve(*, reference=False, oxygen_basis="def2-tzvp"):
    """Matched B_dir SCF with native AO JKfit or blocked packed symmetry maps."""
    if oxygen_basis not in ("def2-svp", "def2-tzvp"):
        raise ValueError("expected SVP or TZVP")
    return ce_ground.solve(
        reference=reference, oxygen_basis=oxygen_basis, frame_type=_Frame
    )
