"""Retarded periodic RPA for GW in a norm-conserving plane-wave basis.

Atomic units, reciprocal *rows* including 2 pi, spinor bands as rows. No PAW
augmentation, metallic/intraband response, transverse current or vacuum sea.
The two time orderings are separate even in the absence of time reversal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from atomx.embedding.band_bse import coulomb
from atomx.embedding.density_vertices import q_partners, transition_density_q


@dataclass(frozen=True)
class BlochBlock:
    """All selected bands at one k, occupied first, within one Hamiltonian.

    Coefficients have shape (band, spinor component, plane wave), with the
    same ordered Miller vectors for each component. Supply complete degenerate
    manifolds and one global spin frame. No extra k or spin weighting here.
    """

    k_fractional: np.ndarray
    energy_ha: np.ndarray
    miller: np.ndarray
    coefficients: np.ndarray


def _array(value, kinds):
    a = np.asarray(value)
    if a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError("unexpected dtype or non-finite input")
    return a


def _frequency(z):
    a = _array(z, "iufc")
    if a.ndim != 1 or not a.size or np.any((a.imag <= 0) & (a != 0)):
        raise ValueError(
            "use a frequency vector in the upper half plane or static zero"
        )
    return a.astype(complex, copy=False)


@dataclass(frozen=True)
class SignedPoles:
    """Sum of sign(d) R^H R / (z - d), with complex transition rows R."""

    energy_ha: np.ndarray
    rows: np.ndarray

    def __post_init__(self):
        d = _array(self.energy_ha, "iuf")
        r = _array(self.rows, "iufc")
        if (
            d.ndim != 1
            or not d.size
            or np.any(d == 0)
            or r.ndim != 2
            or r.shape[0] != d.size
            or not r.shape[1]
        ):
            raise ValueError("need nonzero signed energies and one row per pole")
        object.__setattr__(self, "energy_ha", d.astype(float, copy=False))
        object.__setattr__(self, "rows", r.astype(complex, copy=False))

    def evaluate(self, z_ha):
        """Evaluate in the upper half plane or at static zero in O(Nt NG²) per z."""
        z = _frequency(z_ha)
        d, r = self.energy_ha, self.rows
        out = np.empty((len(z), r.shape[1], r.shape[1]), complex)
        sign, adjoint = np.sign(d), r.conj().T
        for i, w in enumerate(z):
            out[i] = (adjoint * (sign / (w - d))) @ r
        return out

    def moments(self):
        """Exact matrix coefficients of 1/z and 1/z², including both signs."""
        d, r = self.energy_ha, self.rows
        return tuple((r.conj().T * w) @ r for w in (np.sign(d), np.abs(d)))


@dataclass(frozen=True)
class ScreenedResponse:
    """Symmetric dielectric convention. W includes the instantaneous interaction."""

    epsilon: np.ndarray
    inverse: np.ndarray
    w: np.ndarray
    loss: np.ndarray
    max_solve_residual: float


def _geometry(q_fractional, reciprocal, fields):
    q, b = (
        _array(x, "iuf").astype(float, copy=False) for x in (q_fractional, reciprocal)
    )
    g = _array(fields, "iu")
    if (
        q.shape != (3,)
        or b.shape != (3, 3)
        or np.linalg.det(b) == 0
        or g.ndim != 2
        or g.shape[1] != 3
        or len(np.unique(g, axis=0)) != len(g)
        or not np.any((g == 0).all(axis=1))
        or np.allclose(q, np.rint(q), rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "need finite non-reciprocal q, a basis and unique fields including G=0"
        )
    return q, b, g


@dataclass(frozen=True)
class FiniteQScreening:
    """Symmetrized independent-particle response P = sqrt(v) chi0 sqrt(v)."""

    q_fractional: np.ndarray
    reciprocal: np.ndarray
    fields: np.ndarray
    polarization: SignedPoles

    def __post_init__(self):
        q, b, g = _geometry(self.q_fractional, self.reciprocal, self.fields)
        if len(g) != self.polarization.rows.shape[1]:
            raise ValueError("need one transition column per field")
        object.__setattr__(self, "q_fractional", q)
        object.__setattr__(self, "reciprocal", b)
        object.__setattr__(self, "fields", g)

    @property
    def v(self):
        """Diagonal bare interaction 4 pi / |q+G|² in Hartree bohr³."""
        return coulomb((self.fields + self.q_fractional) @ self.reciprocal)

    @property
    def head(self):
        return int(np.flatnonzero((self.fields == 0).all(axis=1))[0])

    def solve(self, z_ha):
        unit = np.eye(len(self.fields))
        eps = unit - self.polarization.evaluate(z_ha)
        inv = np.linalg.solve(eps, np.broadcast_to(unit, eps.shape))
        residual = float(np.max(np.abs(eps @ inv - unit)))
        scale = np.sqrt(self.v)
        return ScreenedResponse(
            eps,
            inv,
            scale[:, None] * inv * scale,
            -inv[:, self.head, self.head].imag,
            residual,
        )

    def correlation_modes(self, *, max_transitions=1024):
        """Exact poles of W-v for small systems, retaining negative frequencies.

        For J=diag(sign(d)) and A=|d|+RR^H=LL^H, the matrix inversion lemma
        gives eps^-1-I = R^H (zJ-A)^-1 R. Diagonalize L^H J L (Hermitian)
        so the signed residues factor without a non-Hermitian eigensolve.
        Uses O(Nt²) workspace, O(Nt³) work, never truncates the input space.
        """
        d, r = self.polarization.energy_ha, self.polarization.rows
        if len(d) > max_transitions:
            raise ValueError(
                "dense mode budget exceeded, use solve(z) for the full response"
            )
        a = r @ r.conj().T
        a[np.diag_indices_from(a)] += np.abs(d)
        lower = np.linalg.cholesky(a)
        e, u = np.linalg.eigh((lower.conj().T * np.sign(d)) @ lower)
        rows = u.conj().T @ solve_triangular(lower, r, lower=True)
        return SignedPoles(e, np.sqrt(np.abs(e))[:, None] * rows * np.sqrt(self.v))


def build_screening(
    *,
    mesh,
    k_fractional,
    reciprocal,
    q_fractional,
    fields,
    nocc: int,
    spin_multiplicity: int,
    load: Callable[[int], BlochBlock],
) -> FiniteQScreening:
    """Build both branches for a gapped full uniform k mesh, streaming PW states.

    load(i) must return the same Bloch snapshot each time. No implicit spin
    degeneracy. Use 1 for explicit spinors, 1 or 2 for scalar wavefunctions.
    The number of empty states may vary with k. The reciprocal basis determines
    the cell volume. Fields are integer G labels, including the observed G=0.
    """
    k = _array(k_fractional, "iuf")
    q, b, g = _geometry(q_fractional, reciprocal, fields)
    p, wraps = q_partners(k, mesh, q)
    if (
        not isinstance(nocc, (int, np.integer))
        or nocc < 1
        or spin_multiplicity not in (1, 2)
    ):
        raise ValueError("invalid occupied band count or spin multiplicity")
    volume = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    scale = np.sqrt(spin_multiplicity * coulomb((g + q) @ b) / (len(k) * volume))
    components = None

    def checked(i):
        nonlocal components
        block = load(int(i))
        k_i = _array(block.k_fractional, "iuf")
        e = _array(block.energy_ha, "iuf").astype(float, copy=False)
        c = _array(block.coefficients, "iufc").astype(complex, copy=False)
        if (
            k_i.shape != (3,)
            or not np.allclose(k_i, k[i], rtol=0, atol=1e-10)
            or e.ndim != 1
            or len(e) <= nocc
            or c.ndim != 3
            or len(c) != len(e)
            or c.shape[1] not in (1, 2, 4)
            or (components is not None and c.shape[1] != components)
            or (c.shape[1] > 1 and spin_multiplicity != 1)
        ):
            raise ValueError(
                "inconsistent k labels, bands, spin components or multiplicity"
            )
        components = c.shape[1]
        flat = c.reshape(len(c), -1)
        if not np.allclose(flat @ flat.conj().T, np.eye(len(e)), rtol=0, atol=1e-8):
            raise ValueError("expected orthonormal norm-conserving Bloch spinors")
        return e, c, block.miller

    occupied, empty = slice(None, nocc), slice(nocc, None)
    deltas, rows = [], []
    vmax, cmin = -np.inf, np.inf
    for i, j in enumerate(p):
        ei, ci, gi = checked(i)
        ej, cj, gj = checked(j)
        vmax, cmin = max(vmax, ei[occupied].max()), min(cmin, ei[empty].min())
        for final, initial in ((empty, occupied), (occupied, empty)):
            de = ej[final, None] - ei[None, initial]
            rho = sum(
                transition_density_q(
                    cj[final, s], ci[initial, s], gj, gi, g, wrap=wraps[i]
                )
                for s in range(ci.shape[1])
            )
            deltas.append(de.ravel())
            rows.append(rho.reshape(-1, len(g)) * scale)
    if cmin <= vmax:
        raise ValueError("require an insulating global gap")
    poles = SignedPoles(np.concatenate(deltas), np.concatenate(rows))
    return FiniteQScreening(q, b, g, poles)
