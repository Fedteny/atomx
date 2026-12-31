"""Magnetic trace for a single K vacancy and continuum-only Auger dispersion."""

import numpy as np

from atomx.angular.csf_hamiltonian import two_body_angular
from atomx.angular.recoupling import l_of_kappa


def kll_angular(kappa_a: int, kappa_b: int) -> dict[int, np.ndarray]:
    """Return signed direct/exchange coefficient rows, by continuum kappa.

    Both donor subshells are filled n=2 spinors. Equal kappa means the
    *same* subshell. For each allowed outgoing channel, multiply its
    matrix by [R(1s,a;eps,b), R(1s,b;eps,a)] (Coulomb ranks l_a,l_b).
    Squaring the resulting amplitudes and summing rows gives the norm
    averaged over a single unpolarized 1s vacancy. Count each unordered
    donor pair once. For delta-energy normalized continuum spinors the
    partial width in Hartree is 2 pi times that norm.
    """
    if any(type(k) is not int or k not in (-1, 1, -2) for k in (kappa_a, kappa_b)):
        raise ValueError("only filled L subshells are supported")

    def terms(ke, me, mh, k1, m1, k2, m2):
        # At a 1s vertex parity and the triangle rule select a single rank.
        return dict(two_body_angular(-1, mh, ke, me, k1, m1, k2, m2)).get(
            l_of_kappa(k1), 0.0
        )

    def projections(k):
        return range(1 - 2 * abs(k), 2 * abs(k), 2)

    channels = {}
    for ke in (-1, 1, -2, 2, -3):
        rows = []
        for ma in projections(kappa_a):
            for mb in projections(kappa_b):
                if kappa_a == kappa_b and ma >= mb:
                    continue
                for mh in (-1, 1):
                    me = ma + mb - mh
                    if me not in projections(ke):
                        continue
                    direct = terms(ke, me, mh, kappa_a, ma, kappa_b, mb)
                    exchange = terms(ke, me, mh, kappa_b, mb, kappa_a, ma)
                    if direct or exchange:
                        rows.append((direct, -exchange))
        if rows:
            channels[ke] = np.array(rows) / np.sqrt(2.0)
    return channels


def retarded_self_energy(kinetic, widths, weights, *, shell, on_shell_width, cutoff):
    r"""Return the partial retarded self-energy at one positive shell energy.

    Use common energy units for all arguments. Relative to the daughter
    threshold, `kinetic` and `weights` form an open quadrature on (0,cutoff).
    Widths are full widths, including the 2 pi factor, evaluated at the
    supplied continuum energies. Supply the on-shell width independently.
    Subtract the pole analytically without a regulator:

    .. math::
        \mathrm{Re}\,\Sigma(x) = \frac{1}{2\pi}\left[
        \int_0^B \frac{\Gamma(t)-\Gamma(x)}{x-t}\,dt
        + \Gamma(x)\log\frac{x}{B-x} \right],\qquad
        \mathrm{Im}\,\Sigma(x)=-\Gamma(x)/2 .

    The caller owns energy-grid convergence, smoothness near the pole,
    high-energy tails and the exclusion of double-counted discrete poles.
    """
    arrays = tuple(map(np.asarray, (kinetic, widths, weights)))
    if any(a.ndim != 1 or a.dtype.kind not in "fiu" for a in arrays):
        raise ValueError("real one-dimensional data required")
    energy, gamma, w = (a.astype(float, copy=False) for a in arrays)
    if not (
        energy.shape == gamma.shape == w.shape
        and energy.size >= 2
        and np.isfinite([energy, gamma, w]).all()
        and np.all(np.diff(energy) > 0)
        and np.isfinite([shell, on_shell_width, cutoff]).all()
        and 0 < shell < cutoff
        and 0 < energy[0] < energy[-1] < cutoff
        and np.all(gamma >= 0)
        and on_shell_width >= 0
        and np.all(w > 0)
        and np.isclose(w.sum(), cutoff, rtol=1e-12, atol=0)
        and np.all(energy != shell)
    ):
        raise ValueError("invalid open channel, widths or quadrature")
    pv = w @ ((gamma - on_shell_width) / (shell - energy))
    pv += on_shell_width * (np.log(shell) - np.log(cutoff - shell))
    if not np.isfinite(pv):
        raise ArithmeticError("nonfinite principal value")
    return complex(pv / (2 * np.pi), -on_shell_width / 2)
