"""Total-spin probabilities for a single collinear Slater determinant.

The overlap of the determinant with a spin rotation is a polynomial in
cos²(theta/2) times cos(theta/2)**abs(N_alpha-N_beta).  Expanding in the
diagonal Wigner functions gives a probability for each S, summed over all
other quantum numbers. No spin Hamiltonian or energy projection is implied.
"""

from dataclasses import dataclass
from math import cos, fsum

import numpy as np


@dataclass(frozen=True)
class SpinProjection:
    """Normalized spin-sector weights in ascending total-spin order."""

    n_alpha: int
    n_beta: int
    principal_cosines: tuple[float, ...]
    probabilities: tuple[float, ...]

    @property
    def twice_spin(self) -> tuple[int, ...]:
        """2S values from |N_alpha-N_beta| to N_alpha+N_beta in steps of two."""
        return tuple(
            range(abs(self.n_alpha - self.n_beta), self.n_alpha + self.n_beta + 1, 2)
        )

    @property
    def spin_squared(self) -> float:
        """Expectation value of S² in units of hbar²."""
        return fsum(
            p * j * (j + 2) / 4
            for j, p in zip(self.twice_spin, self.probabilities, strict=True)
        )

    def rotation_overlap(self, theta: float) -> float:
        """Overlap with a rotation about the spin y axis by theta radians."""
        c = cos(theta / 2)
        value = c ** abs(self.n_alpha - self.n_beta)
        for s in self.principal_cosines:
            value *= s * s + (1 - s * s) * c * c
        return value


def _matrix(raw):
    a = np.asarray(raw)
    if a.ndim != 2 or a.dtype.kind not in "iufc" or not np.isfinite(a).all():
        raise ValueError("expected finite real or complex matrices")
    return a.astype(np.complex128 if np.iscomplexobj(a) else np.float64, copy=False)


def _occupied_basis(c):
    """Orthonormal span, including nonorthogonal occupied-orbital gauges."""
    if not c.shape[1]:
        return c
    if c.shape[1] > c.shape[0]:
        raise ValueError("too many occupied orbitals for the spatial basis")
    # Individual column rescaling leaves the normalized determinant invariant.
    scale = np.max(abs(c), axis=0)
    if not np.all(scale > 0):
        raise ValueError("zero occupied orbital")
    u, s, _ = np.linalg.svd(c / scale, full_matrices=False)
    if s[-1] <= np.finfo(float).eps * max(c.shape) * s[0]:
        raise ValueError("linearly dependent occupied orbitals")
    return u


def _probabilities(singular, d):
    """Jacobi expansion of the rotation kernel with nonnegative coefficients."""
    # coef[r] multiplies u**r, u = cos²(theta/2), after factoring cos(theta/2)**d.
    coef = np.array([1.0])
    for s in singular:
        coef = np.convolve(coef, [s * s, (1 - s) * (1 + s)])

    # Contribution of u**r to S=d/2+l equals
    # (2l+d+1) r! (r+d)! / [(r-l)! (r+d+l+1)!], l<=r.
    # Recur in l instead of taking differences of large alternating terms.
    r = np.arange(len(coef), dtype=float)
    terms = coef * (d + 1) / (r + d + 1)
    weights = [float(terms.sum())]
    for l in range(len(singular)):
        terms = (
            terms[1:]
            * (r[l + 1 :] - l)
            / (r[l + 1 :] + d + l + 2)
            * ((2 * l + d + 3) / (2 * l + d + 1))
        )
        weights.append(float(terms.sum()))
    return tuple(weights)


def project_collinear(alpha, beta, overlap=None) -> SpinProjection:
    """Project an occupied alpha/beta determinant onto each total spin S.

    Pass matrices with one column per occupied spatial orbital in the same
    AO basis. Each spin set must be full column rank, but need not already
    be normalized. The AO overlap matrix must be Hermitian positive definite
    (identity by default). An empty spin set has shape (n_ao, 0). Complex
    orbital coefficients are supported. Fractional occupations, general
    two-component spinors and multideterminant states are outside this model.

    The two occupied subspaces are orthonormalized in the AO metric. For
    each principal cosine s the rotation determinant contributes
    s² + (1-s²) cos²(theta/2). The subsequent spin decomposition needs
    O(n²) work and O(n) storage for n = min(N_alpha, N_beta).
    """
    a, b = _matrix(alpha), _matrix(beta)
    nao, na = a.shape
    nb = b.shape[1]
    if not nao or b.shape[0] != nao:
        raise ValueError("need the same nonempty AO basis for both spin sets")
    if overlap is not None:
        s = _matrix(overlap)
        if s.shape != (nao, nao) or not np.allclose(
            s, s.conj().T, atol=1e-13, rtol=1e-13
        ):
            raise ValueError("expected a Hermitian AO overlap in the orbital basis")
        try:
            root = np.linalg.cholesky(s).conj().T
        except np.linalg.LinAlgError as exc:
            raise ValueError("AO overlap must be positive definite") from exc
        a, b = root @ a, root @ b
    q, r = _occupied_basis(a), _occupied_basis(b)
    singular = np.linalg.svd(q.conj().T @ r, compute_uv=False)
    if np.any(singular > 1 + 64 * np.finfo(float).eps * nao):
        raise ArithmeticError("invalid occupied-space principal cosine")
    # Only remove roundoff above the mathematical upper bound of one.
    singular = np.minimum(singular, 1.0)
    weights = _probabilities(singular, abs(na - nb))
    if not abs(fsum(weights) - 1) <= 64 * np.finfo(float).eps * (1 + len(weights)):
        raise ArithmeticError("spin probabilities do not sum to one")
    return SpinProjection(na, nb, tuple(map(float, singular)), weights)
