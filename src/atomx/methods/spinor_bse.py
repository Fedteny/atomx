"""Full static J=1 odd-parity Bethe–Salpeter response of closed-shell atoms.

No-pair Dirac–Coulomb, one-shot diagonal G0W0@DHF and dRPA W(0). Use
only with converged bare Dirac–Fock results on identical P/Q grids.
All energies and frequencies in Hartree, polarizability in atomic units.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from atomx.methods import rpa
from atomx.methods import spinor_gw as gw


@dataclass(frozen=True)
class Excitations:
    """Positive-frequency E1 lines; columns of X,Y refer to the same root."""

    omega: np.ndarray
    strength: np.ndarray
    x: np.ndarray
    y: np.ndarray
    defect: float

    def alpha(self, z):
        """Isotropic polarizability for a scalar retarded frequency."""
        z = complex(z)
        if not np.isfinite(z) or z.imag < 0 or np.any(z * z == self.omega**2):
            raise ValueError("retarded frequency off the poles required")
        return np.sum(self.strength / (self.omega**2 - z * z))


def solve(a, b, d):
    """Solve A±B by two Cholesky factors and a metric-normalized SVD."""
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape != (d.size, d.size)
        or d.ndim != 1
        or not d.size
        or any(np.iscomplexobj(t) or not np.isfinite(t).all() for t in (a, b, d))
        or not all(np.allclose(t, t.T, rtol=1e-12, atol=1e-10) for t in (a, b))
    ):
        raise ValueError("real symmetric A and B and matching E1 vector required")
    left = np.linalg.cholesky(a - b)
    right = np.linalg.cholesky(a + b)
    omega, u, v = gw._svd(left.T @ right)
    root = np.sqrt(omega)
    # L.T @ (X-Y) = U sqrt(Omega), R.T @ (X+Y) = V sqrt(Omega).
    # The inverse form avoids magnifying roundoff in high-energy rows.
    plus = linalg.solve_triangular(right.T, v) * root
    minus = linalg.solve_triangular(left.T, u) * root
    x, y = (plus + minus) * 0.5, (plus - minus) * 0.5
    scale = np.maximum(1, omega)
    defect = max(
        np.max(abs(plus.T @ minus - np.eye(len(omega)))),
        np.max(abs((a @ x + b @ y - x * omega) / scale)),
        np.max(abs((a @ y + b @ x + y * omega) / scale)),
    )
    if not defect < 1e-7:
        raise ArithmeticError(f"BSE equation or metric defect {defect}")
    return Excitations(omega, (2 / 3) * omega * (d @ plus) ** 2, x, y, float(defect))


def _correlation(ref, indices, blocks):
    """Screen only the electron-hole attraction, in both time orderings."""
    a = np.zeros((len(indices),) * 2)
    b = np.zeros_like(a)
    orders = [key[1] for key in ref.keys]
    for i, (p, h) in enumerate(indices):
        for j, (q, g) in enumerate(indices):
            _, ax, _, bx = rpa._ph_angular(
                orders[p], orders[h], orders[q], orders[g], 2
            )
            for k, c in ax:
                if k in blocks:
                    _, _, hh, pp = blocks[k]
                    a[i, j] -= c * pp[p, q][hh[h, g]]
            for k, c in bx:
                if k in blocks:
                    table, w, _, _ = blocks[k]
                    b[i, j] -= c * w[table[p, g], table[q, h]]
    return a, b


@dataclass(frozen=True)
class Response:
    """Common reference, ordered particle-hole basis, screening and controls."""

    reference: gw.Reference
    pairs: tuple
    screening: gw.Screening
    tdhf: Excitations
    bse: Excitations
    tda: Excitations


def dipole(result, *, lmax, roots=None, save_holes=()):
    """Build and solve the full E1 chain plus TDHF and BSE-TDA controls.

    Use roots=None for the complete positive complement through lmax.
    save_holes retains self-energy poles for selected occupied (n,kappa).
    """
    ref = gw.reference(result, lmax=lmax, roots=roots)
    return _dipole(ref, save_holes)


def _dipole(ref, save_holes):
    save_holes = tuple(save_holes)
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    if not pairs or not set(save_holes) <= set(ref.occupied):
        raise ValueError("need active E1 pairs and valid occupied labels")
    index = {k: i for i, k in enumerate(ref.keys)}
    indices = [(index[p], index[h]) for p, h in pairs]
    active = sorted({i for row in indices for i in row})
    w = gw.screen(ref, active, save_poles=tuple(index[i] for i in save_holes))
    orbitals = dict(zip(ref.keys, ref.spinors, strict=True))
    a, b = rpa._ph_kernels(pairs, orbitals, ref.cache, 2)
    d = rpa._dipole_vector(pairs, orbitals, ref.cache.bsp_data)
    a += np.diag([ref.energies[p] - ref.energies[h] for p, h in indices])
    control = solve(a, b, d)
    da, db = _correlation(ref, indices, w.blocks)
    shift = dict(zip(active, w.shift, strict=True))
    a += da + np.diag([shift[p] - shift[h] for p, h in indices])
    b += db
    return Response(
        ref, pairs, w, control, solve(a, b, d), solve(a, np.zeros_like(b), d)
    )
