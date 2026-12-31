"""Retarded propagation from a tabulated continuum spectral density."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def resolvent_weights(energy: ArrayLike, z: ArrayLike) -> NDArray[np.complex128]:
    """Integrate linear spectral hats against 1/(z-E) on a finite band.

    Use strictly increasing real knots and a vector of retarded energies in
    the same unit and reference. The dimensionless (len(z), len(energy))
    result acts on the knot axis of a continuous, piecewise linear density:
    G = np.einsum("zk,kij->zij", weights, rho). Keep complex cross terms,
    e.g. for the joint projection in projected_dyson. Reuse weights across
    channels sharing the band and z; block z at the caller for large grids.

    Real queries take the upper rim: principal value minus i*pi times the
    density inside the band. Real endpoints are excluded (log singularity
    for a nonzero edge value). Rescale first if nonzero coordinates or
    imaginary parts are outside [1e-250, 1e250] in magnitude.
    No tails, occupation, broadening or factors
    of 1/pi are added. The caller supplies a continuum density per energy,
    not discrete pole residues, and is responsible for its positivity,
    missing weight outside the window and physical continuum convergence.
    """
    x, query = np.asarray(energy), np.asarray(z)
    if x.ndim != 1 or x.size < 2 or x.dtype.kind not in "fiu":
        raise ValueError("expected a real energy grid")
    if query.ndim != 1 or not query.size or query.dtype.kind not in "fiuc":
        raise ValueError("expected a vector of retarded energies")
    x = x.astype(float, copy=False)
    query = query.astype(np.complex128, copy=False)
    if not np.isfinite(x).all() or np.any(x[1:] <= x[:-1]):
        raise ValueError("expected finite strictly increasing knots")
    if not np.isfinite(query).all() or np.any(query.imag < 0):
        raise ValueError("energies must be finite and retarded")
    for values in (x, query.real, query.imag):
        size = np.abs(values)
        if np.any((size > 1e250) | ((size != 0) & (size < 1e-250))):
            raise ValueError("rescale energies to avoid floating-point extremes")
    if np.any((query == x[0]) | (query == x[-1])):
        raise ValueError("real band endpoint")

    # Cell log J = log(z-a) - log(z-b). At an interior knot the divergent
    # real log cancels between adjacent cells; assign the same finite part
    # on either side and split the retarded jump equally.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        h = np.diff(x)
        d = query[:, None] - x
        on_knot = d == 0
        log_abs = np.log(np.where(on_knot, 1.0, np.abs(d)))
        a, b = d[:, :-1], d[:, 1:]
        eta = np.abs(query.imag[:, None])
        # Normalize the two vectors separately. One distance may be a
        # lifetime at a band edge, the other an entire bandwidth.
        length = np.where(on_knot, 1.0, np.abs(d))
        la, lb = length[:, :-1], length[:, 1:]
        angle = np.arctan2(
            (h / np.maximum(la, lb)) * (eta / np.minimum(la, lb)),
            (a.real / la) * (b.real / lb) + (eta / la) * (eta / lb),
        )
        angle[on_knot[:, :-1] | on_knot[:, 1:]] = np.pi / 2
        integral = -np.diff(log_abs) - 1j * angle
        far = np.abs(a) >= 8 * h
        denom = np.where(far, 1.0, h)
        left = 1 - b / denom * integral
        right = a / denom * integral - 1

        # Outside the near field the direct expressions subtract nearly
        # equal terms. Integrate the geometric series of 1/(z-E) instead.
        r = np.broadcast_to(h, a.shape)[far] / a[far]
        lsum = np.zeros_like(r)
        rsum = np.zeros_like(r)
        for n in range(18, 0, -1):
            lsum = r * (lsum + 1 / (n * (n + 1)))
            rsum = r * (rsum + 1 / (n + 1))
        left[far], right[far] = lsum, rsum
        out = np.zeros(d.shape, dtype=np.complex128)
        out[:, :-1] = left
        out[:, 1:] += right
    return out
