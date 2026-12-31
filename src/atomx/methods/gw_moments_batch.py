"""Batch finite-q empty-by-occupied density matrices over local fields."""

import numpy as np


def density(empty, occupied, shifts, *, max_bytes=2**28):
    """Return <empty|rho|occupied> as (empty band, occupied band, field).

    Both inputs are scalar finite_q.BlochBlock objects in one reciprocal
    basis. shifts includes the integer k+q wrap for every requested G.
    Pre-scatter the small occupied side only. max_bytes limits the dense
    occupied workspace per tile, excluding results and the input states.
    """

    def data(block):
        g = np.asarray(block.miller)
        c = np.asarray(block.coefficients)
        if (
            g.ndim != 2
            or g.shape[1] != 3
            or g.dtype.kind not in "iu"
            or not len(g)
            or np.max(abs(g.astype(float))) > 2**30
            or len(np.unique(g, axis=0)) != len(g)
            or c.ndim != 3
            or c.shape[1:] != (1, len(g))
            or not len(c)
            or c.dtype.kind not in "cfi"
            or not np.isfinite(c).all()
        ):
            raise ValueError("need unique Miller triples and finite scalar bands")
        return g.astype(np.int64, copy=False), np.asarray(c[:, 0], complex)

    h, a = data(empty)
    g, b = data(occupied)
    delta = np.asarray(shifts)
    if (
        delta.ndim != 2
        or delta.shape[1] != 3
        or not len(delta)
        or delta.dtype.kind not in "iu"
        or np.max(abs(delta.astype(float))) > 2**30
    ):
        raise ValueError("integer reciprocal shifts required")
    delta = delta.astype(np.int64, copy=False)
    tile = min(len(delta), int(max_bytes) // (16 * len(h) * len(b)))
    if tile < 1:
        raise MemoryError("need at least one occupied field")
    lo = np.minimum(h.min(0), g.min(0) + delta.min(0))
    shape = np.maximum(h.max(0), g.max(0) + delta.max(0)) - lo + 1
    if np.prod(shape.astype(object)) > 16 * max(len(g), len(h)):
        # A sparse, widely separated Miller basis should not allocate a
        # three-dimensional box. The public direct operator is exact.
        from atomx.embedding.density_vertices import transition_density_q

        return transition_density_q(a, b, h, g, delta, wrap=np.zeros(3, int))
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    table = np.full(np.prod(shape), -1, dtype=int)
    table[(h - lo) @ stride] = np.arange(len(h))
    start = (g - lo) @ stride
    answer = np.empty((len(a), len(b), len(delta)), complex)
    for offset in range(0, len(delta), tile):
        part = delta[offset : offset + tile]
        # C contiguous occupied-band slabs, then a single BLAS contraction.
        x = np.zeros((len(part), len(b), len(h)), complex)
        for f, d in enumerate(part @ stride):
            p = table[start + d]
            keep = p >= 0
            x[f][:, p[keep]] = b[:, keep]
        y = a.conj() @ x.reshape(-1, len(h)).T
        answer[:, :, offset : offset + len(part)] = y.reshape(
            len(a), len(part), len(b)
        ).transpose(0, 2, 1)
    return answer
