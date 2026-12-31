"""Bounded Taylor evaluation of a matrix-valued Cauchy sum, real poles."""

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _accumulate(poles, amp, bounds, centers, widths, order):
    r = len(amp)
    result = np.zeros((len(centers), order, r, r), np.complex128)
    for p in range(len(poles)):
        k = np.searchsorted(bounds, poles[p])
        x = (poles[p] - centers[k]) / widths[k]
        for i in range(r):
            for j in range(i, r):
                a = amp[i, p].conjugate() * amp[j, p]
                for l in range(order):
                    result[k, l, i, j] += a
                    a *= x
    for i in range(r):
        for j in range(i):
            result[:, :, i, j] = result[:, :, j, i].conjugate()
    return result


def fold(poles, amp, z):
    """Return sum_p a*_ip a_jp/(z-e_p), for positive poles.

    The expansion variable obeys |(e_p-c)/(z-c)| <= 1/4. At order
    26 the analytic error is at most 4^-26 times the sum of absolute
    term magnitudes, separate from roundoff in the accumulation.
    """
    if np.iscomplexobj(poles):
        raise ValueError("poles must be real")
    poles = np.asarray(poles, float)
    amp = np.asarray(amp, complex)
    z = np.asarray(z, complex)
    if (
        poles.ndim != 1
        or not len(poles)
        or amp.ndim != 2
        or amp.shape[1] != len(poles)
        or z.ndim != 1
        or not len(z)
        or not all(np.isfinite(x).all() for x in (amp, poles, z))
        or poles.min() <= 0
        or np.any((z.real != 0) & (z.imag == 0))
    ):
        raise ValueError("need positive real poles and nonsingular probes")
    start, end = poles.min(), poles.max()
    # Split only close to the probes. Guard the total workspace even if
    # a caller requests vanishing broadening.
    if len(amp) > 64:
        raise MemoryError("Cauchy direction budget exceeded")
    centers = []
    widths = []
    right = []
    while not right or start < end:
        radius = np.min(abs(z - start)) / 6
        stop = min(start + 2 * radius, end)
        if (
            stop <= start
            and start < end
            or len(right) >= 8192
            or (len(right) + 1) * 26 * 16 * (len(amp) ** 2 + len(z)) > 2**29
        ):
            raise MemoryError("unresolved Cauchy intervals")
        centers.append((start + stop) / 2)
        widths.append((stop - start) / 2 if stop > start else radius)
        right.append(stop)
        start = stop
    centers = np.array(centers)
    widths = np.array(widths)
    order = 26
    m = _accumulate(poles, amp, np.array(right), centers, widths, order)
    inv = 1 / (z[:, None] - centers)
    if np.max(abs(inv * widths)) > 0.25:
        raise ArithmeticError("Cauchy series outside convergence domain")
    g = np.empty((len(z), len(centers), order), complex)
    g[:, :, 0] = inv
    for l in range(1, order):
        g[:, :, l] = g[:, :, l - 1] * (inv * widths)
    return (g.reshape(len(z), -1) @ m.reshape(-1, len(amp) ** 2)).reshape(
        len(z), len(amp), len(amp)
    )
