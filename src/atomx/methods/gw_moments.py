"""Absolute finite-q density moments for a scalar gapped Bloch insulator.

Hartree units. The source is a *unitary* plane-wave translation in the
unprojected Hilbert space. At finite basis size there are two distinct
questions: the f sum of the actual projected poles and the target set by
the full Hamiltonian (including nonlocal terms). No pole is rescaled.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from atomx.embedding.density_vertices import q_partners, transition_density_q
from atomx.methods.finite_q import BlochBlock, FiniteQScreening, SignedPoles


@dataclass(frozen=True)
class Tail:
    """One positive-frequency moment quadrature and its negative partner.

    This estimates the missing *head* polarizability, not an excitation or
    linewidth. The static interval is conditional on a complete spectrum
    above the stated threshold. For nonreciprocal systems the two branches
    generally cannot share a quadrature.
    """

    weight_ha: float
    first_ha2: float
    threshold_ha: float

    def __post_init__(self):
        vals = np.array((self.weight_ha, self.first_ha2, self.threshold_ha))
        if (
            not np.isfinite(vals).all()
            or np.min(vals) <= 0
            or self.energy_ha < self.threshold_ha
        ):
            raise ValueError("invalid positive tail or centroid below threshold")

    @property
    def energy_ha(self):
        return self.first_ha2 / (2 * self.weight_ha)

    @property
    def static_bounds(self):
        """Bounds on the positive contribution to epsilon(0) from Jensen."""
        return (
            2 * self.weight_ha / self.energy_ha,
            2 * self.weight_ha / self.threshold_ha,
        )


@dataclass(frozen=True)
class Head:
    """Two time orders of scalar transition strengths at fixed q.

    The last included band at each k is a guard band. A cutoff is a final
    energy above the valence maximum. The caller must retain complete
    degenerate manifolds at the requested cutoff. No interpolation in k.
    """

    q_fractional: np.ndarray
    reciprocal: np.ndarray
    signed_gaps_ha: np.ndarray
    empty_ha: np.ndarray
    residues_ha: np.ndarray
    occupied_overlap_ha: float
    total_norm_ha: float
    nonlocal_ratio: float
    guard_ha: float

    @property
    def local_ha2(self):
        q = self.q_fractional @ self.reciprocal
        return self.total_norm_ha * (q @ q)

    @property
    def target_ha2(self):
        return self.local_ha2 * (1 + self.nonlocal_ratio)

    def projection(self, cutoff_ha):
        """Return the explicit head-only RPA problem below a fixed cutoff."""
        if (
            not 0 < cutoff_ha < self.guard_ha
            or np.min(abs(self.empty_ha - cutoff_ha)) < 1e-8
        ):
            raise ValueError("incomplete or ambiguous empty manifold at cutoff")
        use = self.empty_ha < cutoff_ha
        if not use.any():
            raise ValueError("empty projected set")
        d = self.signed_gaps_ha[use]
        w = self.residues_ha[use]
        # Combine only exactly degenerate transitions. Both signed branches
        # are sampled explicitly. No assumed inversion or time reversal.
        d, idx = np.unique(d, return_inverse=True)
        return self._screening(d, np.bincount(idx, weights=w))

    def _screening(self, d, w):
        return FiniteQScreening(
            self.q_fractional,
            self.reciprocal,
            np.zeros((1, 3), int),
            SignedPoles(d, np.sqrt(w[:, None])),
        )

    def reciprocal_tail(self, cutoff_ha):
        """For a time-reversal invariant scalar potential, append both poles.

        The two branches must also agree in the sampled moments. This is
        a check, not a way to infer the physical symmetry from a few sums.
        """
        p = self.projection(cutoff_ha).polarization
        d = p.energy_ha
        w = abs(p.rows[:, 0]) ** 2
        keep = d > 0
        for a in (w, w * abs(d)):
            if not np.isclose(a[keep].sum(), a[~keep].sum(), rtol=1e-7, atol=1e-11):
                raise ValueError("unequal branch moments")
        tail = Tail(
            self.total_norm_ha - self.occupied_overlap_ha - w.sum() / 2,
            self.target_ha2 - w @ abs(d),
            cutoff_ha,
        )
        return self._screening(
            np.r_[d, tail.energy_ha, -tail.energy_ha],
            np.r_[w, tail.weight_ha, tail.weight_ha],
        ), tail


def scalar_head(
    *,
    mesh,
    k_fractional,
    reciprocal,
    q_fractional,
    nocc: int,
    spin_multiplicity: int,
    load: Callable[[int], BlochBlock],
    nonlocal_trace: Callable[[BlochBlock, np.ndarray, np.ndarray, int], float],
):
    """Full-mesh head and independent Hamiltonian double commutator.

    nonlocal_trace(block, B, shift_cartesian, nocc) returns the *sum*
    of occupied <u|Vnl(k+shift)|u> without k or spin factors. Pass a
    zero-valued function for an explicitly local Hamiltonian. The same
    stationary Bloch snapshot must back both this trace and all bands.
    """
    k = np.asarray(k_fractional)
    q = np.asarray(q_fractional)
    b = np.asarray(reciprocal)
    partners, wraps = q_partners(k, mesh, q)
    if (
        b.shape != (3, 3)
        or not np.isfinite(b).all()
        or abs(np.linalg.det(b)) == 0
        or not np.isrealobj(b)
        or np.allclose(q, np.rint(q), rtol=0, atol=1e-8)
        or type(nocc) is not int
        or nocc < 1
        or spin_multiplicity not in (1, 2)
    ):
        raise ValueError("need reciprocal basis, finite q, occupations and spin")
    qcart = q @ b
    q2 = qcart @ qcart
    volume = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    scale2 = 4 * np.pi * spin_multiplicity / (volume * q2 * len(k))

    def get(i):
        z = load(int(i))
        e = z.energy_ha
        c = z.coefficients
        if (
            e.ndim != 1
            or len(e) <= nocc
            or e.dtype.kind != "f"
            or not np.isfinite(e).all()
            or c.shape != (len(e), 1, len(z.miller))
            or np.any(np.diff(e) < -1e-9)
            or not np.allclose(z.k_fractional, k[i], atol=1e-10, rtol=0)
        ):
            raise ValueError("expected ordered scalar bands at the supplied k")
        return z, e, c[:, 0]

    occupied = slice(0, nocc)
    empty = slice(nocc, None)
    vbm, cbm, high = -np.inf, np.inf, np.inf
    occupied_weight = correction = 0.0
    gaps = []
    weights = []
    terminal = []
    zero = np.zeros((1, 3), dtype=int)
    for i, j in enumerate(partners):
        a, ea, ca = get(i)
        z, ez, cz = get(j)
        vbm = max(vbm, ea[occupied].max())
        cbm = min(cbm, ea[empty].min())
        high = min(high, ea[-1])
        if not np.allclose(
            ca[occupied] @ ca[occupied].conj().T, np.eye(nocc), atol=1e-8, rtol=0
        ):
            raise ValueError("nonorthogonal occupied space")
        # Each sign has a different final-state projector. Include the
        # occupied-occupied block once for the zeroth-moment complement.
        plus = transition_density_q(
            cz, ca[occupied], z.miller, a.miller, zero, wrap=wraps[i]
        )[:, :, 0]
        minus = transition_density_q(
            cz[occupied], ca[empty], z.miller, a.miller, zero, wrap=wraps[i]
        )[:, :, 0]
        occupied_weight += np.sum(abs(plus[occupied]) ** 2)
        for sign, rho, ev, ec in (
            (1, plus[empty], ea[occupied], ez[empty]),
            (-1, minus.T, ez[occupied], ea[empty]),
        ):
            gaps.append(sign * (ec[:, None] - ev).ravel())
            weights.append(abs(rho.ravel()) ** 2 * scale2)
            terminal.append(np.repeat(ec, nocc))
        values = np.array([nonlocal_trace(a, b, t * qcart, nocc) for t in (-1, 0, 1)])
        if (
            values.shape != (3,)
            or not np.isrealobj(values)
            or not np.isfinite(values).all()
        ):
            raise ValueError("invalid nonlocal trace")
        correction += values[0] + values[2] - 2 * values[1]
    if not cbm > vbm:
        raise ValueError("require global gap")
    return Head(
        q,
        b,
        np.concatenate(gaps),
        np.concatenate(terminal) - vbm,
        np.concatenate(weights),
        occupied_weight * scale2,
        nocc * len(k) * scale2,
        correction / (q2 * nocc * len(k)),
        high - vbm,
    )


class GroupedPoles(SignedPoles):
    """Evaluate exact common denominators once, with bounded Gram tiles.

    Best suited to symmetry-unfolded bands and many frequencies. The fully
    expanded residues remain available for moments and mode decompositions.
    """

    def evaluate(self, z_ha, *, tile=1024):
        from atomx.methods.finite_q import _frequency

        if type(tile) is not int or tile < 1:
            raise ValueError("positive Gram tile required")
        z = _frequency(z_ha)
        r = self.rows
        d = self.energy_ha
        order = np.argsort(d, kind="stable")
        poles, starts = np.unique(d[order], return_index=True)
        n_g = r.shape[1]
        out = np.zeros((len(z), n_g * n_g), complex)
        ends = np.r_[starts[1:], len(order)]
        for start in range(0, len(poles), tile):
            p = poles[start : start + tile]
            grams = np.empty((len(p), n_g, n_g), complex)
            for t in range(len(p)):
                i = t + start
                mat = r[order[starts[i] : ends[i]]]
                grams[t] = mat.conj().T @ mat
            out += (np.sign(p) / (z[:, None] - p)) @ grams.reshape(len(p), -1)
        return out.reshape(len(z), n_g, n_g)
