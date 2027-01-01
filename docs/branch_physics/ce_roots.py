"""Hermitian quasiparticle reduction of a real matrix attachment self-energy."""

from __future__ import annotations

import numpy as np


def effective(energy, pieces, lower, upper):
    """Solve one quasiparticle root per ordered eigenvalue in one symmetry sector without pole compression.

    A pole contributes sym(left @ right.T). With a one-sided exchange
    vertex this can be indefinite. Check each retained pole strength and
    record the sum of negative eigenvalue magnitudes before any combination
    of coincident poles. The latter is an upper bound, not a causality proof.
    """
    n = len(energy)
    if not lower < min(energy) <= max(energy) < upper or np.any(np.diff(energy) < 0):
        raise ValueError("need ordered orbitals inside the common pole gap")
    poles = np.concatenate([x[0] for x in pieces])
    if not np.isfinite(poles).all() or np.any((poles > lower) & (poles < upper)):
        raise ValueError("pole in the declared analytic interval")
    rows, cols = np.tril_indices(n)
    if len(poles) * len(rows) > 24_000_000:
        raise MemoryError("sector residue table exceeds 192 MB")
    weights = np.empty((len(rows), len(poles)))
    start = 0
    negative = np.empty(len(poles))
    for pole, left, right in pieces:
        stop = start + len(pole)
        if left.shape != right.shape or left.shape != (n, len(pole)):
            raise ValueError("pole and vertex shapes disagree")
        for j, (a, b) in enumerate(zip(rows, cols, strict=True)):
            weights[j, start:stop] = 0.5 * (left[a] * right[b] + left[b] * right[a])
        negative[start:stop] = 0.5 * np.maximum(
            0.0,
            np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
            - np.sum(left * right, axis=0),
        )
        start = stop
    roots = []
    z = []
    vectors = []
    residual = []
    h0 = np.diag(energy)
    for k, x in enumerate(energy):
        for _ in range(16):
            inv = 1 / (x - poles)
            h = h0.copy()
            h[rows, cols] += weights @ inv
            h[cols, rows] = h[rows, cols]
            values, states = np.linalg.eigh(h)
            v = states[:, k]
            err = np.linalg.norm(h @ v - x * v)
            # v.T (1-dSigma/dE) v, including both symmetric entries.
            norm = 1 + (
                (v[rows] * v[cols] * np.where(rows == cols, 1.0, 2.0)) @ weights
            ) @ (inv * inv)
            if not norm > 0:
                raise ArithmeticError("nonpositive quasiparticle norm")
            if err < 1e-12:
                break
            x = x + (values[k] - x) / norm
            if not lower < x < upper:
                raise ArithmeticError("Dyson step crosses a pole")
        else:
            raise ArithmeticError("central Dyson root did not converge")
        if norm < 1 - 1e-10:
            raise ArithmeticError("central residue exceeds unity")
        roots.append(float(x))
        vectors.append(v)
        z.append(float(1 / norm))
        residual.append(float(err))
    u, s, vt = np.linalg.svd(np.array(vectors).T)
    if s.min() < 1e-6 or np.any(np.diff(roots) < -1e-11):
        raise ArithmeticError("ambiguous attachment subspace")
    # Undo nonorthogonality symmetrically. Residues are not populations.
    # Bounding the negative part of each residue bounds I-Sigma'
    # uniformly between the selected roots. This says nothing about
    # satellites between this window and the first pole.
    distances = np.minimum(abs(poles - min(roots)), abs(poles - max(roots)))
    lower_bound = 1 - np.sum(negative / distances**2)
    c = u @ vt
    return (c * roots) @ c.T - h0, dict(
        orbital_Ha=energy.tolist(),
        root_Ha=roots,
        quasiparticle_weight=z,
        residual_Ha=residual,
        minimum_singular=float(s.min()),
        margin_Ha=float(min(min(roots) - lower, upper - max(roots))),
        n_poles=len(poles),
        negative_trace_bound_Ha2=float(negative.sum()),
        central_metric_lower_bound=float(lower_bound),
    )
