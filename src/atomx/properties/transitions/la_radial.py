"""Electrostatic and radial building blocks for a local La oxygen cage.

No periodic electrons. Positions and charges in atomic units. A common
potential zero applies to all electron and hole coordinates.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, erfc


def _integer_vectors(maximum):
    return np.stack(
        np.meshgrid(*[np.arange(-x, x + 1) for x in maximum]), axis=-1
    ).reshape(-1, 3)


@dataclass(frozen=True)
class Ewald:
    """Charged sites from a neutral orthorhombic lattice, omitting a fragment."""

    points: np.ndarray
    charges: np.ndarray
    omit: np.ndarray
    reciprocal: np.ndarray
    coefficients: np.ndarray
    eta: float

    def at(self, xyz):
        """Evaluate potential of positive sources at regular or removed sites."""
        distances = np.linalg.norm(np.asarray(xyz)[:, None, :] - self.points, axis=2)
        active = distances[:, ~self.omit]
        if np.any(active < 1e-9):
            raise ValueError("potential singularity at a retained ion")
        v = (erfc(self.eta * active) / active) @ self.charges[~self.omit]
        d = distances[:, self.omit]
        smear = np.divide(
            erf(self.eta * d),
            d,
            out=np.full_like(d, 2 * self.eta / np.sqrt(np.pi)),
            where=d > 1e-10,
        )
        v -= smear @ self.charges[self.omit]
        return (
            v
            + (
                np.exp(-1j * np.asarray(xyz) @ self.reciprocal.T) @ self.coefficients
            ).real
        )

    def potential_matrix(self, mol):
        """Analytic AO matrix of the potential, before the electron minus sign."""
        from pyscf import df, gto, lib
        from pyscf.gto import ft_ao

        if mol.cart:
            raise ValueError("spherical AO representation required")
        n = mol.nao
        packed = np.zeros(n * (n + 1) // 2)
        for i, j in lib.prange(0, len(self.points), 64):
            aux = gto.fakemol_for_charges(self.points[i:j], self.eta**2)
            integral = df.incore.aux_e2(mol, aux, intor="int3c2e_sph", aosym="s2ij")
            packed -= integral @ self.charges[i:j]
        for i, j in lib.prange(0, len(self.coefficients), 64):
            g = self.reciprocal[i:j]
            integral = ft_ao.ft_aopair(mol, g, aosym="s2")
            packed += (self.coefficients[i:j] @ integral).real
        result = lib.unpack_tril(packed)
        points = self.points[~self.omit]
        q = self.charges[~self.omit]
        for i, j in lib.prange(0, len(q), 64):
            integral = mol.intor("int1e_grids", hermi=1, grids=points[i:j])
            result += np.einsum("kij,k->ij", integral, q[i:j])
        return result


def ewald(cell, sites, charges, removed, eta, cutoff, reciprocal_scale):
    """Spherical real and reciprocal truncations. Use one vector per ±G pair."""
    lengths = np.asarray(cell, float)
    x = np.asarray(sites, float)
    q = np.asarray(charges, float)
    removed = np.asarray(removed, float)
    if (
        lengths.shape != (3,)
        or q.ndim != 1
        or not q.size
        or removed.ndim != 2
        or removed.shape[1] != 3
        or not len(removed)
        or np.any(lengths <= 0)
        or not np.isfinite(lengths).all()
        or not np.isfinite([eta, cutoff, reciprocal_scale]).all()
        or min(eta, cutoff, reciprocal_scale) <= 0
        or abs(q.sum()) > 1e-10
        or x.shape != (len(q), 3)
        or not np.isfinite(x).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("invalid neutral cell")
    indices = _integer_vectors(
        np.ceil((cutoff + np.max(abs(x), axis=0)) / lengths).astype(int)
    )
    xyz = (indices[:, None, :] * lengths + x).reshape(-1, 3)
    keep = np.linalg.norm(xyz, axis=1) <= cutoff
    xyz = xyz[keep]
    z = np.tile(q, len(indices))[keep]
    match = np.linalg.norm(xyz[None, :, :] - removed[:, None, :], axis=2) < 1e-9
    if not np.all(match.sum(axis=1) == 1) or np.any(match.sum(axis=0) > 1):
        raise ValueError("missing or repeated explicit ion")
    gmax = 2 * eta * reciprocal_scale
    step = 2 * np.pi / lengths
    ids = _integer_vectors(np.ceil(gmax / step).astype(int))
    half = ids[np.arange(len(ids)), np.argmax(ids != 0, axis=1)] > 0
    gv = ids[half] * step
    gv = gv[np.linalg.norm(gv, axis=1) <= gmax]
    g2 = np.sum(gv**2, axis=1)
    rho = np.exp(1j * gv @ x.T) @ q
    prefactor = 8 * np.pi / lengths.prod() * np.exp(-g2 / (4 * eta**2)) / g2
    return Ewald(xyz, z, match.any(axis=0), gv, prefactor * rho, eta)


def radial_shell(block):
    """Map the first 21 scalar excitons onto p⁻¹f with a fixed angular frame.

    The hole is the slow index, then the f radial function and magnetic index.
    No individual eigenvector phase is used. All energies in the input unit.
    """
    n = len(block)
    if (
        n % 21
        or n == 0
        or block.shape != (n, n)
        or not np.allclose(block, block.T, atol=1e-11, rtol=0)
    ):
        raise ValueError("expected a real symmetric p-to-f operator")
    values, vectors = np.linalg.eigh(block)
    gap = None if n == 21 else values[21] - values[20]
    if gap is not None and gap < 1e-9:
        raise ValueError("incomplete low-energy shell")
    heads = np.arange(n).reshape(3, -1)[:, :7].ravel()
    panel = vectors[:, :21]
    a, s, b = np.linalg.svd(panel[heads].T, full_matrices=False)
    if min(s**2) <= 1e-10:
        raise ValueError("rank deficient radial frame")
    modes = panel @ (a @ b)
    residual = np.linalg.norm(block @ modes - modes @ (modes.T @ block @ modes))
    if residual > 1e-9:
        raise ArithmeticError("non-invariant radial shell")
    return modes, min(s**2), gap


def real_frame(jj_to_spin):
    """Time-reversal real combinations of the three triplet rows."""
    from scipy.linalg import block_diag

    if jj_to_spin.shape != (84, 84) or not np.allclose(
        jj_to_spin.conj().T @ jj_to_spin, np.eye(84), atol=1e-9, rtol=0
    ):
        raise ValueError("unitary 5p⁻¹4f multiplet frame required")
    theta = block_diag(1, 1j, np.array([[1j, 1j], [1, -1]]) / np.sqrt(2))
    return np.kron(theta, np.eye(21)) @ jj_to_spin


def embed(molecular, gas, polarization, rotation, levels, metric, *, active=False):
    """Replace the complete low atomic manifold without adding its TDA twice.

    All inputs use the same energy unit. Return a real H in spin-channel
    order, local row indices, and complex columns of the gas-state map.
    """
    from scipy.linalg import block_diag

    n = len(gas[0])
    m = len(molecular[0])
    if (
        np.shape(gas) != (2, n, n)
        or np.shape(molecular) != (2, m, m)
        or m < n
        or polarization.shape != (n, n)
        or levels.shape != (84,)
    ):
        raise ValueError("incomplete radial or spin blocks")
    panels = [radial_shell(t) for t in gas]
    low = block_diag(*[panels[i][0] for i in (0, 1, 1, 1)])
    free = block_diag(gas[0], gas[1], gas[1], gas[1])
    if metric.shape != (n, n):
        raise ValueError("wrong radial metric")
    frame = real_frame(rotation)
    reference = (frame * levels) @ frame.conj().T
    if np.max(abs(reference.imag)) > 1e-9:
        raise ValueError("time reversal broken")
    d = reference.real - low.T @ free @ low
    residue = np.max(
        np.abs((free + low @ d @ low.T) @ low @ frame - (low @ frame) * levels)
    )
    if residue > 1e-8:
        raise ArithmeticError("atomic replacement mismatch")
    raw = [metric @ p[0] for p in panels]
    allowed = [np.linalg.svd(r, full_matrices=False) for r in raw]
    weights = [min(s**2) for _, s, _ in allowed]
    if min(weights) < 1e-10 or max(max(s**2) for _, s, _ in allowed) > 1 + 1e-8:
        raise ValueError("invalid active shell projection")
    if active:
        pair = [u @ v for u, _, v in allowed]
        low = block_diag(*[pair[i] for i in (0, 1, 1, 1)])
    h = block_diag(molecular[0], molecular[1], molecular[1], molecular[1])
    indices = np.concatenate([np.arange(n) + i * m for i in range(4)])
    h[np.ix_(indices, indices)] += low @ d @ low.T + np.kron(np.eye(4), polarization)
    return (
        h,
        indices,
        low @ frame,
        dict(
            gas_shell_weights=[p[1] for p in panels],
            gas_shell_gaps_eV=[p[2] for p in panels],
            active_weights=weights,
            gas_residual_eV=residue,
        ),
    )
