"""Retarded Feshbach integrals of a positive box continuum measure.

The kinetic argument is total energy minus daughter energy, in Hartree.
No bound-state poles, negative-energy sea or radiative terms are included.
"""

import numpy as np

from atomx.properties.transitions.parent_energy import LinearDensity


def _ratios(value):
    """Return (1+x) log(1+x)/x - 1 without cancellation at x=0."""
    small = abs(value) < 1e-4
    out = np.empty_like(value)
    x = value[~small]
    if np.iscomplexobj(value):
        # Here |x| < 1/2. Complex log1p on some BLAS hosts forms
        # log(abs(1+x)) explicitly and discards far-field moments.
        log = 0.5 * np.log1p(2 * x.real + abs(x) ** 2) + 1j * np.arctan2(
            x.imag, 1 + x.real
        )
    else:
        log = np.log1p(x)
    out[~small] = ((1 + x) / x) * log - 1
    x = value[small]
    out[small] = x * (0.5 + x * (-1 / 6 + x * (1 / 12 - x / 20)))
    return out


def _closed(box, kinetic):
    """All rows strictly below the cut. Integrate positive hats directly."""
    a = box.nodes[None, :-1] - kinetic[:, None]
    x = box.spacing / a
    left = _ratios(x)
    out = -left
    out[:, 0] -= np.log1p(box.nodes[0] / -kinetic)
    # log(1+x)/x - 1 = left - log(1+x), stable also as t -> 0-.
    out[:, 1:] += left[:, :-1] - np.log1p(x[:, :-1])
    return out * box.scale**2


def closed_shift(box, kinetic, amplitudes, *, spectator=None):
    """Closed rows of a symmetric on-shell removal-energy reduction.

    Sum this exactly once with LinearDensity.matrix(...)[0]. Each row uses
    its own real shell energy. This symmetric *reduction* is not a common
    energy Green function. The latter uses retarded_weights below.
    """
    t, a = np.asarray(kinetic), np.asarray(amplitudes)
    if (
        not isinstance(box, LinearDensity)
        or t.ndim != 1
        or not t.size
        or not np.isrealobj(t)
        or np.any(t == 0)
        or not np.isfinite(t).all()
        or a.shape != (len(t) if spectator is None else 1, len(box.scale))
        or not np.isrealobj(a)
        or not np.isfinite(a).all()
    ):
        raise ValueError("require finite real amplitudes away from the threshold")
    closed = t < 0
    weight = _closed(box, t[closed])
    out = np.zeros((len(t), len(t)))
    if spectator is None:
        out[closed] = (a[closed] * weight) @ a.T
    else:
        p = np.asarray(spectator)
        if (
            p.shape != out.shape
            or not np.isrealobj(p)
            or not np.isfinite(p).all()
            or not np.allclose(p, p.T, rtol=0, atol=1e-10)
            or not np.allclose(p @ p, p, rtol=0, atol=1e-10)
        ):
            raise ValueError("require an orthogonal spectator projector")
        out[closed] = (weight @ (a[0] ** 2))[:, None] * p[closed]
    return (out + out.T) / 2


def retarded_weights(box, kinetic, *, derivative=False):
    """Complex weights for Σ(z) = ∫ρ(x)/(z-x) dx or its derivative.

    Contract the last axis with the *unscaled* box-amplitude outer
    products. The result for real energies is the upper boundary value,
    with Im Σ = -πρ. The first density is extended to zero energy and
    the last is tapered to zero over one interval, as in LinearDensity.
    No broadening, extrapolation of a pole to another sheet or
    quasiparticle renormalization is implicit.
    """
    z = np.asarray(kinetic, dtype=np.complex128)
    if (
        not isinstance(box, LinearDensity)
        or z.ndim > 1
        or not z.size
        or not np.isfinite(z).all()
        or np.any(z.imag < 0)
        or np.any(z == 0)
    ):
        raise ValueError("require a finite retarded argument off the threshold")
    x = box.nodes - z[..., None]
    # Use the lower lip for log(x-z), including real z on the cut.
    x.imag = -z.imag[..., None]
    a, b = x[..., :-1], x[..., 1:]
    h = box.spacing
    if derivative and np.any(x == 0):
        raise ValueError("logarithmic derivative at a density knot")
    log = np.log(x, out=np.zeros_like(x), where=x != 0)
    if derivative:
        slopes = -np.diff(log, axis=-1) / h
        first = 1 / z
    else:
        slopes = np.diff(x * log, axis=-1) / h - 1
        first = np.log(-z.real - 1j * z.imag)
        first = np.where(
            (z.real > 0) & (z.imag == 0), np.log(abs(z)) - 1j * np.pi, first
        )
    out = -slopes
    out[..., 0] += first
    out[..., 1:] += slopes[..., :-1]

    # For distant intervals avoid differences between large logarithms.
    # Compute contributions along both hats from the nearer endpoint.
    far = np.minimum(abs(a), abs(b)) > 2 * h
    if np.any(far):
        h = np.broadcast_to(h, a.shape)
        left, right = np.zeros_like(a), np.zeros_like(a)
        v, u = h[far] / a[far], -h[far] / b[far]
        if derivative:
            # log(1+x)/x - 1 = _ratios(-x/(1+x)).
            left[far] = _ratios(u) / a[far]
            right[far] = -_ratios(v) / b[far]
        else:
            left[far], right[far] = -_ratios(v), _ratios(u)
        paired = far[..., 1:] & far[..., :-1]
        out[..., 1:] = np.where(paired, right[..., :-1] + left[..., 1:], out[..., 1:])
        head = far[..., 0] & (abs(z) > 2 * box.nodes[0])
        if np.any(head):
            f = box.nodes[0]
            constant = f / (z * (f - z)) if derivative else -np.log1p(-f / z)
            out[..., 0] = np.where(head, constant + left[..., 0], out[..., 0])
    # Fill the real-axis absorptive part from the two local hats. Distant
    # hats have *exactly* zero imaginary weight, even at density knots.
    real_axis = (z.imag == 0).reshape(-1)
    if real_axis.any():
        y = z.real.reshape(-1)
        rows = out.reshape(len(y), -1)
        rows.imag[real_axis] = 0
        i = np.flatnonzero(real_axis & (y > 0) & (y < box.nodes[-1]))
        low = i[y[i] < box.nodes[0]]
        if not derivative:
            rows.imag[low, 0] = -np.pi
        j = i[y[i] >= box.nodes[0]]
        k = np.searchsorted(box.nodes, y[j], side="right") - 1
        slope = np.pi / box.spacing[k]
        alpha = slope * (y[j] - box.nodes[k])
        rows.imag[j, k] = slope if derivative else alpha - np.pi
        nonterminal = k < len(box.scale) - 1
        rows.imag[j[nonterminal], k[nonterminal] + 1] = (
            -slope if derivative else -alpha
        )[nonterminal]
    return out * box.scale**2
