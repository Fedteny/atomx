"""Transfer an initial guess between Dirac spline grids, never energies or operators."""

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, solve, solve_triangular


def project_guess(result, target):
    """Project a converged real DF spinor set onto the target quadrature.

    For the standard DBSR boundary convention remove one spline at the
    origin and two at the outer radius. Use the native P and Q orders
    independently. Preserve lower-n ordering during metric orthonormalization.
    Only for initialization of a new stationary solve with the same shells.
    """
    source = result._bsp_data
    if not result.converged or not source or not result.orbitals_raw:
        raise ValueError("expected converged radial spinors")
    if (
        source["t"][0] != target["t"][0]
        or source["t"][-1] != target["t"][-1]
        or any(
            g["ksq"] - g["ksp"] not in (0, 1)
            or g["nsq"] != g["ns"]
            or g["nsq"] - g["nsp"] != g["ksq"] - g["ksp"]
            for g in [source, target]
        )
    ):
        raise ValueError("require equal radial interval and valid spline orders")
    points = target["gr"].ravel()
    weights = target["grw"].ravel()
    if not np.all(weights > 0):
        raise ValueError("invalid quadrature")
    keys = [(k, i) for k, v in result.orbitals_raw.items() for i in range(len(v))]
    cols = []
    gram = 0.0
    for c, (knots, comp) in enumerate([("tp", "p"), ("t", "q")]):
        n = source["ns" + comp]
        m = target["ns" + comp]
        coeff = np.stack([result.orbitals_raw[k][i][c][:n] for k, i in keys], axis=1)
        if not np.isrealobj(coeff) or not np.isfinite(coeff).all():
            raise ValueError("invalid Dirac coefficients")
        values = BSpline(
            source[knots], coeff, source["ks" + comp] - 1, extrapolate=False
        )(points)
        basis = BSpline.design_matrix(points, target[knots], target["ks" + comp] - 1)[
            :, 1 : m - 2
        ]
        adjoint = basis.T.multiply(weights)
        overlap = (adjoint @ basis).toarray()
        projected = solve(overlap, adjoint @ values, assume_a="pos")
        gram += projected.T @ overlap @ projected
        padded = np.zeros((target["ns"], len(keys)))
        padded[1 : m - 2] = projected
        cols.append(padded)
    orbitals = {}
    for k, block in result.orbitals_raw.items():
        ids = [j for j, (kk, i) in enumerate(keys) if kk == k]
        lower = cholesky(gram[np.ix_(ids, ids)], lower=True)
        p, q = [solve_triangular(lower, v[:, ids].T, lower=True) for v in cols]
        orbitals[k] = [
            (p[i].copy(), q[i].copy(), n) for i, (_, _, n) in enumerate(block)
        ]
    return orbitals
