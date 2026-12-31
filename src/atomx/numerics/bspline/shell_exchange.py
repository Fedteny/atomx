"""Common Fock fields on an immutable snapshot of real radial spinors."""

import numpy as np

from atomx.numerics.bspline import convol


def direct_field(p, q, weights, cache):
    """Monopole fields of a signed, already occupation-weighted density."""
    ws = cache.bsp_data
    n = ws["ns"]
    if (
        weights.ndim != 1
        or p.shape != (len(weights), n)
        or q.shape != p.shape
        or any(
            v.dtype != np.float64 or not np.all(np.isfinite(v)) for v in (weights, p, q)
        )
    ):
        raise ValueError("invalid signed radial sources")
    density = {}
    for x, stack in zip(("p", "q"), (p, q), strict=True):
        order = ws["ks" + x]
        d = np.zeros((n, order))
        convol._accumulate_direct_density_batch(d, stack, weights, -1, n, order)
        density[x] = d
    blocks = []
    for x in ("p", "q"):
        order = ws["ks" + x]
        field = np.zeros((n, n))
        for y, d in density.items():
            factors = cache.get_coulomb_factors(0, x + y + x + y)
            band = convol._convol_case1_semiseparable_t(
                *factors, d, n, order, ws["ks" + y]
            )
            convol._banded_to_full_add(field, band, n, order, 1.0)
        blocks.append(field)
    return blocks


def projected_field(h0, p, q, direct, exchange, indices, cache):
    """Return the occupied projection, sharing one operator across columns.

    The caller supplies the complete per-source multipole weights. Only
    the QP cross block is necessary because the real operator is Hermitian.
    """
    idx = np.asarray(indices)
    n = cache.bsp_data["ns"]
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or not len(idx)
        or not (idx.min() >= 0 and idx.max() < len(p))
        or p.shape != q.shape
        or p.shape != (len(p), n)
        or len(direct) != 2
        or any(x.shape != (n, n) for x in direct)
        or h0.shape != (2 * n, 2 * n)
    ):
        raise ValueError("invalid projected field dimensions")
    u, v = p[idx].T, q[idx].T
    vec = np.vstack((u, v))
    proj = vec.T @ (h0 @ vec)
    pp, qq = direct
    proj += u.T @ (pp @ u) + v.T @ (qq @ v)
    for rank, weights in exchange.items():
        pp = cache.exchange_from_orbitals(rank, "pppp", p, p, weights)
        qq = cache.exchange_from_orbitals(rank, "qqqq", q, q, weights)
        qp = cache.exchange_from_orbitals(rank, "qpqp", q, p, weights)
        cross = v.T @ (qp @ u)
        proj += u.T @ (pp @ u) + v.T @ (qq @ v) + cross + cross.T
    return (proj + proj.T) * 0.5
