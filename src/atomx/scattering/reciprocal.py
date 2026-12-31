"""Isotropic K-edge scans in reciprocal, exactly cubic scattering clusters.

For the complex spherical harmonics used by real_space, reciprocity is
U.T @ J = J @ U with J(l,m;l,-m)=(-1)**m, separately at each site.
There is no complex conjugation on U. In the p_z orbit basis Q, this
becomes symmetry of G @ U_red with G = Q.T @ J @ Q. Each row of G has
a single nonzero, generally complex, and its column need not be diagonal.
"""

import warnings
from itertools import product

import numba as nb
import numpy as np
from scipy.linalg.lapack import zsysv, zsysv_lwork

from atomx.scattering import real_space as rs


def _metric(q, m):
    i = np.arange(q.shape[0])
    order = m[i % len(m)]
    g = (q.T @ q[i - 2 * order].multiply(np.where(order % 2, -1, 1)[:, None])).tocsr()
    g.eliminate_zeros()
    if (
        np.any(np.diff(g.indptr) != 1)
        or not np.array_equal(g.indices[g.indices], np.arange(g.shape[0]))
        or not np.array_equal(g.data[g.indices], g.data)
    ):
        raise ArithmeticError("invalid cubic reciprocity metric")
    return g.indices, g.data


def _fold(xyz, sites):
    """Rotate each receiver-emitter pair so the leg has x>=y>=0, z>=0."""
    index = {tuple(p): i for i, p in enumerate(xyz)}
    vectors = {}
    shape = (len(sites), len(xyz))
    block = np.full(shape, -1, dtype=np.int32)
    emitter = np.zeros(shape, dtype=np.int32)
    op = np.zeros(shape, dtype=np.int32)
    actions = list(product((1, -1), (1, -1), range(4)))
    for a, (s, t, turn) in enumerate(actions):
        rotated = xyz * [1, s, t]
        for _ in range(turn):
            rotated = rotated[:, [1, 0, 2]] * [-1, 1, 1]
        x, y, z = (rotated[sites, None] - rotated).transpose(2, 0, 1)
        take = (block < 0) & (x >= y) & (y >= 0) & (z >= 0) & ((x > 0) | (z > 0))
        for i, j in zip(*np.nonzero(take), strict=True):
            block[i, j] = vectors.setdefault((x[i, j], y[i, j], z[i, j]), len(vectors))
            emitter[i, j] = index[tuple(rotated[j])]
            op[i, j] = a
    if not np.array_equal(block < 0, sites[:, None] == np.arange(len(xyz))):
        raise ArithmeticError("missing nonzero cubic leg")
    return np.array(list(vectors)), block, emitter, op, actions


def _layout(xyz, lm, reps, q):
    """Precompute gather rows, signed orbit phases and upper triangle mask."""
    n = len(lm)
    ell, m = np.array(lm).T
    perm, g = _metric(q, m)
    # Row i of G U is g[i] times row perm[i] of the representative U.
    recv = reps[perm]
    sites, inverse = np.unique(recv // n, return_inverse=True)
    if len(reps) * len(xyz) > 4_000_000:
        raise ValueError("projection exceeds four million receiver-channel/site pairs")
    vec, block, emitter, op, actions = _fold(xyz, sites)
    if len(vec) * n * n * 16 > 2**30:
        raise ValueError("translation blocks exceed 1 GiB")
    s, t, turn = np.array(actions).T[:, op[inverse]]
    lrow, mrow = ell[recv % n, None], m[recv % n, None]
    rows = (block[inverse] * n + lrow * (lrow + 1) + s * mrow).astype(np.int32)
    # The rotated receiver has the phase of Q at the transformed channel.
    # Undo it on the bra. The rotated emitter uses Q as a ket, without a star.
    phase = np.where((1 + lrow + mrow) % 2, t, 1) * np.where(mrow % 2, s, 1)
    phase = phase * (1j) ** ((s * mrow * turn) % 4) * g[:, None]
    if np.any(np.diff(q.indptr) > 1):
        raise ArithmeticError("non-monomial orbit expansion")
    cols = np.full(len(xyz) * n, -1, dtype=np.int32)
    coefficients = np.zeros(len(cols), dtype=complex)
    live = np.flatnonzero(np.diff(q.indptr))
    cols[live] = q.indices
    coefficients[live] = q.data
    cols = cols.reshape(-1, n)
    emit = emitter[inverse]
    keep = (rows >= 0) & (cols.max(1)[emit] >= np.arange(len(reps))[:, None])
    starts = np.r_[0, np.cumsum(keep.sum(1))]
    return (
        vec,
        perm,
        g,
        (
            starts,
            rows[keep],
            emit[keep],
            phase[keep],
            cols,
            coefficients.reshape(-1, n),
        ),
    )


@nb.njit(cache=True, nogil=True)
def _project(out, u, weights, starts, rows, emit, phase, columns, coefficients):
    """Fill the upper triangles of G U_red for a small tuple of transmissions.

    A tuple fixes the row width at compilation. Each orbit coefficient is a
    quarter turn, the receiver phase a quarter turn times its multiplicity.
    Put the multiplicity on the real transmissions before touching U. This
    also avoids scaling a large unattenuated translation by the orbit size.
    """
    size = len(starts) - 1
    width = len(out)
    real = np.empty((size, width))
    imag = np.empty((size, width))
    scale = np.empty(width)
    n = u.shape[1]
    for i in range(size):
        real[i:, :] = 0.0
        imag[i:, :] = 0.0
        for a in range(starts[i], starts[i + 1]):
            r = rows[a]
            site = emit[a]
            mult = abs(phase[a])
            direction = phase[a] / mult
            for t in range(width):
                scale[t] = mult * weights[r // n, t]
            for j in range(n):
                k = columns[site, j]
                if k >= i:
                    z = u[r, j] * (direction * coefficients[site, j])
                    for t in range(width):
                        real[k, t] += z.real * scale[t]
                        imag[k, t] += z.imag * scale[t]
        for t in range(width):
            for j in range(i, size):
                out[t][i, j] = complex(real[j, t], imag[j, t])


@nb.njit(cache=True, nogil=True)
def _system(h, b, perm, g):
    """Overwrite H with the upper triangle of G-bHb. Central p_z is row 0."""
    rhs = b * h[0, :]
    for i in range(len(b)):
        for j in range(i, len(b)):
            h[i, j] *= -b[i] * b[j]
        if perm[i] >= i:
            h[i, perm[i]] += g[i]
    return rhs


@nb.njit(cache=True, nogil=True)
def _matvec(h, y):
    """Complex symmetric product. Count the diagonal once in the original row order."""
    out = np.zeros_like(y)
    for i in range(len(y)):
        value = out[i] + h[i, i] * y[i]
        for j in range(i + 1, len(y)):
            value += h[i, j] * y[j]
            out[j] += h[i, j] * y[i]
        out[i] = value
    return out


def _refine(h, rhs, g, work):
    """Reuse a complex64 symmetric factor. Test in the original orbit metric."""
    try:
        from scipy.linalg.lapack import csysv, csytrs
    except ImportError as exc:
        raise ImportError("refinement requires SciPy with LAPACK csytrs") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        a = h.T.astype(np.complex64)
        r = rhs[:, None].astype(np.complex64)
    if not (np.isfinite(a).all() and np.isfinite(r).all()):
        return None
    fac, piv, x, info = csysv(a, r, lower=1, lwork=work, overwrite_a=1)
    if info or not np.isfinite(x).all():
        return None
    y = x[:, 0].astype(complex)
    scale = max(1.0, np.linalg.norm(rhs / g))
    for step in range(5):
        error = rhs - _matvec(h, y)
        residual = np.linalg.norm(error / g) / scale
        if residual < 1e-13:
            return y, residual
        if step == 4 or not np.isfinite(residual):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            correction = error[:, None].astype(np.complex64)
        if not np.isfinite(correction).all():
            return None
        dy, info = csytrs(fac, piv, correction, lower=1)
        if info or not np.isfinite(dy).all():
            return None
        y += dy[:, 0]


def _direct(h, rhs, g, work):
    # The transpose of the C-order upper triangle is Fortran lower.
    # Preserve the matrix and right hand side for a residual in the original basis.
    _, _, y, info = zsysv(h.T, rhs[:, None], lower=1, lwork=work)
    if info:
        raise np.linalg.LinAlgError(f"symmetric scattering solve failed: info={info}")
    y = y[:, 0]
    err = (_matvec(h, y) - rhs) / g
    residual = np.linalg.norm(err) / max(1.0, np.linalg.norm(rhs / g))
    return y, residual


def _solve(h, b, perm, g, work, *, refine=False):
    rhs = _system(h, b, perm, g)
    solution = _refine(h, rhs, g, work) if refine else None
    if solution is None:
        if refine:
            warnings.warn(
                "refinement failed, retrying the original complex128 system",
                RuntimeWarning,
                stacklevel=2,
            )
        solution = _direct(h, rhs, g, work)
    y, residual = solution
    # rhs=G b U[:,p], hence out=U[p,:] b = rhs.T / G[p,p].
    return (rhs @ (rhs / g)[perm]) / g[0], (rhs @ y) / g[0], residual


def cubic_k_edge_series(
    positions, k, phases, *, leg_factors=None, orbit_factors=None, refine=False
):
    """Solve an isotropic K-edge series with fixed geometry, momentum and phases.

    As for real_space.k_edge_chi(cubic=True), site 0 absorbs and phases
    [wave number, site, l] are real radians. Each callable in leg_factors
    takes k[:,None] and lengths[None,:] in reciprocal units and returns a
    real [k,leg] amplitude transmission in [0,1]. It must depend only on
    k and length. Alternatively, supply orbit_factors. These take k[:,None]
    and a [leg,3] table of displacement representatives, each with absolute
    components in ascending order. Return one column per representative.
    This enforces inversion and cubic symmetry but distinguishes inequivalent
    directions of equal length. Returns one KEdgeModulation per callable, in order.
    An isolated site has no legs. Only nonempty scans and exact Oh
    symmetry are supported. Caps: 40000 full and 3000 reduced channels,
    lmax 16, four million receiver-channel/site pairs, 256 MiB for the
    transmissions and 1 GiB for translation blocks at one wave number.
    Up to four complex128 channel matrices (at most 550 MiB in total)
    and the LAPACK workspace are additional allocations.

    By default solve in complex128. With refine=True (requires SciPy
    csytrs), use complex64 factors and up to four corrections, measuring
    the original complex128 residual after every solve. Warn and retry in
    complex128 on failure to reach 1e-13. This controls the residual, not
    the forward error near a singularity.
    """
    if not isinstance(refine, (bool, np.bool_)):
        raise ValueError("refine must be boolean")
    k = rs._wave_numbers(k)
    xyz, d = np.asarray(positions), np.asarray(phases)
    if (leg_factors is None) == (orbit_factors is None):
        raise ValueError("supply exactly one of leg_factors and orbit_factors")
    factors = tuple(leg_factors if orbit_factors is None else orbit_factors)
    if not factors or not all(callable(f) for f in factors):
        raise ValueError("expected a nonempty sequence of leg factors")
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or xyz.dtype.kind not in "iuf"
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("expected finite real 3D positions")
    xyz = xyz.astype(float)
    xyz -= xyz[0].copy()
    if len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("expected distinct sites")
    if (
        d.ndim != 3
        or d.shape[:2] != (len(k), len(xyz))
        or d.shape[2] < 2
        or d.dtype.kind not in "iuf"
        or not np.isfinite(d).all()
    ):
        raise ValueError("expected finite real phases[k,site,l]")
    d = d.astype(float, copy=False)
    lmax = d.shape[-1] - 1
    n = (lmax + 1) ** 2
    if n * len(xyz) > 40000 or lmax > 16:
        raise ValueError("cubic budget exceeds 40000 channels or lmax 16")
    lm = rs._lm(lmax)
    reps, q = rs._cubic_z_basis(xyz, d, lm)
    if len(reps) > 3000:
        raise ValueError("cubic sector exceeds 3000 projected channels")
    if len(factors) * (len(k) * 32 + 1024) > 256 * 2**20:
        raise ValueError("scan output exceeds 256 MiB")
    output = np.zeros((len(factors), 3, len(k)))
    if len(xyz) > 1:
        vec, perm, g, layout = _layout(xyz, lm, reps, q)
        if reps[0] != 2 or perm[0] != 0:
            raise ArithmeticError("missing central p_z orbit")
        if len(factors) * len(k) * len(vec) * 8 > 256 * 2**20:
            raise ValueError("attenuation table exceeds 256 MiB")
        if orbit_factors is None:
            args = np.linalg.norm(vec, axis=1)[None, :]
            columns = slice(None)
            count = len(vec)
        else:
            args, columns = np.unique(
                np.sort(np.abs(vec), axis=1), axis=0, return_inverse=True
            )
            columns = columns.ravel()
            count = len(args)
        weights = np.empty((len(factors), len(k), len(vec)))
        for a, factor in enumerate(factors):
            w = np.asarray(factor(k[:, None].copy(), args.copy()))
            if (
                w.shape != (len(k), count)
                or w.dtype.kind not in "iuf"
                or not np.isfinite(w).all()
                or (w < 0).any()
                or (w > 1).any()
            ):
                raise ValueError("expected finite real attenuation[k,leg] in [0,1]")
            weights[a] = w[:, columns]
        work, info = zsysv_lwork(len(reps), lower=1)
        if info:
            raise ArithmeticError("invalid symmetric workspace query")
        ell = np.asarray(lm)[reps % n, 0]
        # Reuse cleared lower triangles and overwrite every upper entry on
        # each projection, including the final partial batch.
        width = min(4, len(factors))
        targets = tuple(np.zeros((len(reps), len(reps)), complex) for _ in range(width))
        for i, blocks in enumerate(rs._translation_blocks(vec, k, lmax)):
            b = np.sqrt(0.5 * np.expm1(2j * d[i, reps // n, ell]))
            if not np.array_equal(b, b[perm]):
                raise ArithmeticError("incompatible site phases in reciprocal channels")
            phase = np.exp(2j * d[i, 0, 1])
            for start in range(0, len(factors), width):
                batch = targets[: len(factors) - start]
                w = weights[start : start + width, i, :].T.copy()
                _project(batch, blocks.reshape(-1, n), w, *layout)
                for a, h in enumerate(batch, start):
                    single, full, residual = _solve(
                        h, b, perm, g, int(work.real), refine=refine
                    )
                    output[a, :, i] = (
                        (phase * single).real,
                        (phase * full).real,
                        residual,
                    )
            del blocks
    if (
        not np.isfinite(output).all()
        or output[:, 2].max() > 1e-9
        or output[:, 1].min() < -1 - 1e-9
    ):
        raise ArithmeticError("nonfinite, unconverged or negative full absorption")
    return [
        rs.KEdgeModulation(k.copy(), single, full, residual, len(reps))
        for single, full, residual in output
    ]
