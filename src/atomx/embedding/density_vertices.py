"""Finite-q density matrix elements between scalar plane-wave states."""

from math import prod

import numpy as np


def _mesh_steps(x):
    """Snap only commensurate steps; leave headroom for exact integer sums."""
    nearest = np.rint(x)
    if not (np.all(np.abs(x) < 2**52)
            and np.allclose(x, nearest, rtol=0, atol=1e-8)):
        raise ValueError("k points or q are not commensurate with the mesh")
    return nearest.astype(np.int64)


def q_partners(k_fractional, mesh, q_fractional):
    """Return permutation p and integer wraps u such that k[p] = k + q - u.

    The complete (nk, 3) fractional mesh may be shifted, reordered and folded.
    q must be an integer number of mesh steps along each reciprocal axis.
    Mesh steps and the resulting wraps must be integral to within 1e-8.
    """
    k, m, q = map(np.asarray, (k_fractional, mesh, q_fractional))
    if (m.shape != (3,) or m.dtype.kind not in "iu" or np.any(m < 1)
            or k.shape != (prod(map(int, m)), 3) or q.shape != (3,)
            or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                   for a in (k, q))):
        raise ValueError("need a complete uniform fractional k mesh and real q")
    m = m.astype(np.int64, copy=False)
    with np.errstate(over="ignore", invalid="ignore"):
        k = k.astype(float, copy=False)
        grid = _mesh_steps((k - k[0]) * m)
        target = grid + _mesh_steps(q.astype(float, copy=False) * m)
    cells = np.ravel_multi_index(tuple(grid.T), m, mode="wrap")
    order = np.argsort(cells)
    if not np.array_equal(cells[order], np.arange(len(k))):
        raise ValueError("duplicate or missing k cell")
    p = order[np.ravel_multi_index(tuple(target.T), m, mode="wrap")]
    wraps = (target - grid[p]) // m
    if not np.allclose(k + q - k[p], wraps, rtol=0, atol=1e-8):
        raise ValueError("noninteger reciprocal wrap")
    return p, wraps


def _keys(g):
    """Compare int64 triplets by their bytes, independent of the bounding box."""
    return np.ascontiguousarray(g).view(np.dtype((np.void, 3 * g.itemsize))).ravel()


def transition_density_q(c_kq, c_k, g_kq, g_k, g_list, *, wrap):
    """Return <m,k'|exp(+i(q+G).r)|n,k> with shape (nb_kq, nb_k, nG).

    k' = k + q - wrap. Each scalar band is a row of unit-normalized plane-wave
    coefficients on its own (npw, 3) Miller basis. All vectors use the same
    reciprocal basis. Missing modes contribute zero. No volume or spin factor.
    The (nG, 3) integer g_list may repeat fields or be empty.
    """
    a, b = map(np.asarray, (c_kq, c_k))
    h, g, fields, u = map(np.asarray, (g_kq, g_k, g_list, wrap))
    if fields.shape == (0,):  # [] or an empty band_bse.g_sphere result.
        fields = np.empty((0, 3), dtype=np.int64)
    # Bound all three summands before casting, including unsigned inputs.
    limit = np.iinfo(np.int64).max // 3
    if (u.shape != (3,) or not h.size or not g.size
            or any(t.ndim != 2 or t.shape[1] != 3 for t in (h, g, fields))
            or any(t.dtype.kind not in "iu" or int(t.min(initial=0)) < -limit
                   or int(t.max(initial=0)) > limit
                   for t in (h, g, fields, u))):
        raise ValueError("expected integer Miller vectors and wrap safe for int64 sums")
    if any(c.ndim != 2 or not len(c) or c.shape[1] != len(basis)
           or c.dtype.kind not in "iufc" or not np.isfinite(c).all()
           for c, basis in ((a, h), (b, g))):
        raise ValueError("need finite coefficients of shape (nb, npw) on each basis")
    h, g, fields, u = (t.astype(np.int64, copy=False) for t in (h, g, fields, u))
    a, b = (c.astype(np.complex128, copy=False) for c in (a, b))
    keys = _keys(h)
    order = np.argsort(keys)
    keys = keys[order]
    if np.any(keys[1:] == keys[:-1]) or len(np.unique(_keys(g))) != len(g):
        raise ValueError("duplicate Miller vector in a plane-wave basis")

    rho = np.empty((len(a), len(b), len(fields)), dtype=np.complex128)
    for j, shift in enumerate(fields + u):
        # h = g + G + wrap; translate first, then contract all band pairs.
        wanted = _keys(g + shift)
        idx = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        matched = keys[idx] == wanted
        rho[:, :, j] = a[:, order[idx[matched]]].conj() @ b[:, matched].T
    return rho
