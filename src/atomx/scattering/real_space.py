"""Elastic curved-wave multiple scattering for K-edge fine structure.

Unit outgoing spherical Hankel source at site 0, complex Y_lm (Condon–
Shortley), regular j_l incident waves. Each scatterer has a diagonal
on-shell t = (exp(2i delta) - 1)/2. The free translation U has no on-site
block. See Rehr & Albers, Phys. Rev. B 41, 8139 (1990) for the site and
angular momentum representation. Here we retain all angular channels up
to the supplied cutoff and solve the finite linear system, not a path list.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import pi, sqrt

import numba as nb
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import spherical_jn, spherical_yn

from atomx.angular.spinor_harmonics import _Y
from atomx.angular.wigner import wigner_3j
from atomx.constants import C_SQ
from atomx.numerics.shooting.dirac_continuum import solve_dirac_continuum_shooting


def _wave_numbers(k):
    k = np.asarray(k)
    if (
        k.ndim != 1
        or not k.size
        or not np.isrealobj(k)
        or not np.isfinite(k).all()
        or np.any(k <= 0)
    ):
        raise ValueError("expected a vector of finite positive wave numbers")
    return k.astype(float)


def spherical_phases(
    k_bohr, potential, radius_bohr, lmax, *, n_grid=2000, interstitial_Ha=None
):
    """Scalar phases (radians) and resolved Dirac phases [k,l,±] in a.u.

    k_bohr is in inverse bohr. Shift the real local potential by its sphere
    boundary value (or by a shared interstitial_Ha for inequivalent sites)
    and set it to zero outside. Match to a free Dirac wave.
    Columns are j=l+1/2 and l-1/2 (s repeated). Average phases modulo pi
    on the short arc, with weights 2j+1. This neglects spin-flip scattering
    and requires a small spin-orbit phase separation.
    """
    k_bohr = _wave_numbers(k_bohr)
    if not np.isfinite(radius_bohr) or radius_bohr <= 0 or lmax < 0:
        raise ValueError("invalid sphere radius or angular cutoff")
    offset = (
        potential(np.array([radius_bohr]))[0]
        if interstitial_Ha is None
        else interstitial_Ha
    )
    if not np.isscalar(offset) or not np.isrealobj(offset) or not np.isfinite(offset):
        raise ValueError("expected a finite real interstitial energy")

    def field(r):
        v = np.asarray(potential(r))
        if not np.isrealobj(v) or not np.isfinite(v).all():
            raise ValueError("expected a finite real static field")
        return np.where(r < radius_bohr, v - offset, 0.0)

    phases = np.empty((len(k_bohr), lmax + 1, 2))
    for i, k in enumerate(k_bohr):
        energy = k**2 / (1 + np.sqrt(1 + k**2 / C_SQ))
        for l in range(lmax + 1):
            for j, kap in enumerate((-(l + 1), l) if l else (-1,)):
                phases[i, l, j] = solve_dirac_continuum_shooting(
                    energy,
                    kap,
                    field,
                    r_max=4 * radius_bohr,
                    n_grid=n_grid,
                    Z_residual=0,
                )[-1]
    phases[:, 0, 1] = phases[:, 0, 0]
    ell = np.arange(lmax + 1)
    split = np.angle(np.exp(2j * (phases[..., 1] - phases[..., 0]))) / 2
    if np.max(np.abs(split)) >= pi / 4:
        raise ValueError("large spin splitting requires a spin-resolved propagator")
    return phases[..., 0] + split * ell / (2 * ell + 1), phases


def _lm(lmax):
    return [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]


@lru_cache(maxsize=2)
def _translation_coefficients(lmax):
    """Map h_L(kR) Y_LM(Rhat) to U_lm,l'm' with R=receiver−emitter."""
    lm = _lm(lmax)
    rows, cols, values = [], [], []
    for i, (l, m) in enumerate(lm):
        for j, (lp, mp) in enumerate(lm):
            q = mp - m
            for rank in range(abs(l - lp), l + lp + 1, 2):
                if abs(q) > rank:
                    continue
                # 4π i^(l−l'+L) ∫ Y_lm* Y_l'm' Y_Lq* dΩ.
                tj = (2 * l, 2 * lp, 2 * rank)
                a = wigner_3j(*tj, 0, 0, 0) * wigner_3j(*tj, -2 * m, 2 * mp, -2 * q)
                scale = sqrt(4 * pi * (2 * l + 1) * (2 * lp + 1) * (2 * rank + 1))
                rows.append(i * len(lm) + j)
                cols.append(rank * (rank + 1) + q)
                values.append((-1) ** (mp + (l - lp + rank) // 2) * scale * a)
    return csr_matrix((values, (rows, cols)), shape=(len(lm) ** 2, (2 * lmax + 1) ** 2))


def _cubic_z_basis(xyz, delta, lm):
    """Exact p_z sector for cubic geometry, acting by D4h signed permutations.

    One representative per surviving orbit. Q expands reduced coefficients
    to the full basis, with unit coefficient on each representative. Thus
    (U Q)[representatives] is the reduced U, with no normalization factors.
    """
    index = {tuple(p): i for i, p in enumerate(xyz)}
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            for i, p in enumerate(xyz[:, perm] * signs):
                j = index.get(tuple(p))
                if j is None or not np.array_equal(delta[:, i], delta[:, j]):
                    raise ValueError(
                        "cubic reduction requires exact Oh geometry and phases"
                    )
    n = len(lm)
    seen, reps, rows, cols, data = set(), [], [], [], []
    for i, (x, y, z) in enumerate(xyz):
        for a, (l, m) in enumerate(lm):
            src = i * n + a
            if src in seen:
                continue
            orbit = {}
            allowed = True
            for s, t in product((1, -1), repeat=2):
                # φ' = s φ + turn π/2, z' = t z. p_z transforms as t.
                u, v = x, s * y
                for turn in range(4):
                    j = index[(u, v, t * z)]
                    dst = j * n + l * (l + 1) + s * m
                    phase = t ** (1 + l + m) * s**m * (-1j) ** ((s * m * turn) % 4)
                    if orbit.setdefault(dst, phase) != phase:
                        allowed = False
                    u, v = -v, u
            seen.update(orbit)
            if allowed:
                rows.extend(orbit)
                cols.extend([len(reps)] * len(orbit))
                data.extend(orbit.values())
                reps.append(src)
    return np.array(reps), csr_matrix(
        (data, (rows, cols)), shape=(n * len(xyz), len(reps))
    )


def _translation_blocks(vectors, k_grid, lmax, *, leg_factor=None):
    """Yield angular blocks [leg, receiver lm, emitter lm] for nonzero legs."""
    n = (lmax + 1) ** 2
    length = np.linalg.norm(vectors, axis=-1)
    theta = np.arccos(vectors[:, 2] / length)
    phi = np.arctan2(vectors[:, 1], vectors[:, 0])
    rank, m = np.array(_lm(2 * lmax)).T
    ang = _Y(rank[:, None], m[:, None], theta, phi)
    coeff = _translation_coefficients(lmax)
    weights = None
    if leg_factor is not None:
        weights = np.asarray(leg_factor(k_grid[:, None], length[None, :]))
        if (
            weights.shape != (len(k_grid), len(length))
            or not np.isrealobj(weights)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or np.any(weights > 1)
        ):
            raise ValueError(
                "leg_factor must supply finite attenuation in [0,1] per k and leg"
            )
    for i, k in enumerate(k_grid):
        x = k * length
        L = np.arange(2 * lmax + 1)[:, None]
        h = spherical_jn(L, x) + 1j * spherical_yn(L, x)
        waves = ang * h[rank]
        if weights is not None:
            waves *= weights[i]
        unique = np.empty((len(length), n * n), complex)
        # Limit sparse × dense temporary storage for extended clusters.
        for start in range(0, len(length), 64):
            # Keep the flattened (receiver, emitter) axis until after the
            # transpose has been written into the contiguous destination.
            unique[start : start + 64] = (coeff @ waves[:, start : start + 64]).T
        yield unique.reshape(-1, n, n)
        del unique


@nb.njit(cache=True)
def _project_orbits(u, gather, columns, factors):
    """Compute (U Q)[reps] directly, preserving unfolded summation order."""
    size = gather.shape[0]
    out = np.zeros((size, size), np.complex128)
    for i in range(size):
        for site in range(gather.shape[1]):
            row = gather[i, site]
            if row < 0:  # no propagation from a site to itself
                continue
            for j in range(u.shape[1]):
                col = columns[site, j]
                if col >= 0:
                    # Q expands a ket. Its signed complex phase is not conjugated.
                    out[i, col] += u[row, j] * factors[site, j]
    return out


def _orbit_layout(basis, n, size, n_sites, n_k):
    """Pack at most one reduced coefficient per full channel for large grids."""
    # Keep the tiled path for small jobs to avoid a cold JIT for less
    # than 512 MiB of cumulative complex128 row gathers.
    if (
        nb.config.DISABLE_JIT
        or size * n_sites * n * n_k < 2**25
        or not isinstance(basis, csr_matrix)
        or basis.shape != (n_sites * n, size)
        or basis.dtype != np.complex128
    ):
        return None
    counts = np.diff(basis.indptr)
    if np.any(counts > 1):
        return None
    active = np.flatnonzero(counts)
    columns = np.full(n_sites * n, -1, dtype=np.int64)
    factors = np.zeros(n_sites * n, dtype=complex)
    columns[active] = basis.indices
    factors[active] = basis.data
    return columns.reshape(n_sites, n), factors.reshape(n_sites, n)


def _propagators(xyz, k_grid, lmax, reps, basis, *, leg_factor=None, tile_rows=64):
    """Build only representative receiving sites, sharing identical legs."""
    n = (lmax + 1) ** 2
    sites, inverse = np.unique(reps // n, return_inverse=True)
    if len(sites) * len(xyz) > 4_000_000:
        raise ValueError("geometry exceeds four million candidate legs")
    legs = xyz[sites, None, :] - xyz
    off = np.any(legs != 0, axis=-1)
    vectors, lookup = np.unique(legs[off], axis=0, return_inverse=True)
    if len(vectors) * n * n * 16 > 2**30:
        raise ValueError("translation blocks exceed 1 GiB")
    # Gather only representative rows. Zero all self-propagation blocks.
    block = np.zeros(off.shape, dtype=int)
    block[off] = lookup.ravel()
    gather = block[inverse] * n + (reps % n)[:, None]
    layout = _orbit_layout(basis, n, len(reps), len(xyz), len(k_grid))
    if layout is not None:
        gather[~off[inverse]] = -1
    for unique in _translation_blocks(vectors, k_grid, lmax, leg_factor=leg_factor):
        if layout is not None:
            matrix = _project_orbits(unique.reshape(-1, n), gather, *layout)
            del unique
            yield matrix
            continue
        # Project before assembling the next tile. A full (representatives,
        # sites*lm) gather otherwise dominates storage for large Oh clusters.
        matrix = np.empty((len(reps), len(reps)), dtype=complex)
        for start in range(0, len(reps), tile_rows):
            part = slice(start, start + tile_rows)
            rows = unique.reshape(-1, n)[gather[part]]
            rows[~off[inverse[part]]] = 0
            block_rows = rows.reshape(len(rows), -1)
            matrix[part] = block_rows if basis is None else (basis.T @ block_rows.T).T
            del rows, block_rows
        del unique
        yield matrix


@dataclass(frozen=True)
class KEdgeModulation:
    """Unweighted, dimensionless χ(k) relative to isolated-absorber intensity."""

    k: np.ndarray
    single: np.ndarray
    full: np.ndarray
    residual: np.ndarray
    channels: int


def k_edge_chi(positions, k, phases, *, cubic=False, leg_factor=None):
    """Isotropic K dipole fine structure, single scattering and all orders.

    Site zero absorbs. Use reciprocal units for k and positions, and real
    elastic phases[k,site,l] in radians, including the central phase.
    Assumes nonoverlapping spherical scatterers. No implicit loss, disorder,
    core hole, or energy offset. cubic=True checks Oh before reducing to p_z.
    Optional leg_factor(k[:,None], distance[None,:]) supplies real amplitude
    transmission [k,leg], applied once per translation including the return.
    This factorization cannot represent arbitrary cross-leg correlations.
    Caps are 4096 full or 40000 cubic channels (3000 after projection),
    lmax 16, four million candidate legs and 1 GiB of translation blocks.
    """
    k = _wave_numbers(k)
    xyz, d = np.asarray(positions), np.asarray(phases)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or not np.isrealobj(xyz)
        or not np.isfinite(xyz).all()
        or len(np.unique(xyz, axis=0)) != len(xyz)
    ):
        raise ValueError("expected distinct finite real site coordinates")
    if (
        d.ndim != 3
        or d.shape[:2] != (len(k), len(xyz))
        or d.shape[2] < 2
        or not np.isrealobj(d)
        or not np.isfinite(d).all()
    ):
        raise ValueError("expected real phases[k,site,l] including p")
    xyz = xyz.astype(float) - xyz[0]
    lmax = d.shape[-1] - 1
    n = (lmax + 1) ** 2
    if n * len(xyz) > (40000 if cubic else 4096) or lmax > 16:
        raise ValueError(
            "finite-cluster budget exceeded (4096 channels or 40000 cubic, lmax 16)"
        )
    lm = _lm(lmax)
    if cubic:
        reps, basis = _cubic_z_basis(xyz, d, lm)
        if len(reps) > 3000:
            raise ValueError("cubic sector exceeds 3000 projected channels")
        p = np.flatnonzero(reps == 2)
    else:
        reps, basis = np.arange(len(xyz) * n), None
        p = np.arange(1, 4)
    size = len(reps)
    single, full, residual = np.zeros((3, len(k)))
    if len(xyz) > 1:
        ell = np.array(lm)[reps % n, 0]
        for i, u in enumerate(
            _propagators(xyz, k, lmax, reps, basis, leg_factor=leg_factor)
        ):
            # F = U t (1 - U t)^-1 U. Balance the intermediate system
            # symmetrically. No division by t, even at a phase zero.
            b = np.sqrt(0.5 * np.expm1(2j * d[i, reps // n, ell]))
            a = np.eye(size) - b[:, None] * u * b
            rhs = b[:, None] * u[:, p]
            out = u[p] * b
            y = np.linalg.solve(a, rhs)
            residual[i] = np.linalg.norm(a @ y - rhs) / max(1.0, np.linalg.norm(rhs))
            phase = np.exp(2j * d[i, 0, 1])
            single[i] = (phase * np.trace(out @ rhs)).real / len(p)
            full[i] = (phase * np.trace(out @ y)).real / len(p)
    if (
        not np.isfinite([single, full, residual]).all()
        or np.max(residual) > 1e-9
        or np.min(full) < -1 - 1e-9
    ):
        raise ArithmeticError("nonfinite, unconverged or negative full absorption")
    return KEdgeModulation(k, single, full, residual, size)
