"""On-shell matrix dispersion in a manifold of correlated parents."""

import numpy as np


class LinearDensity:
    """Piecewise-linear continuum Gram density in kinetic energy (Ha).

    Positive-energy box orbitals are divided by sqrt(dE/dn) using centered
    secants with one-sided endpoints. Extend the first density to zero
    (attractive Coulomb threshold), taper the final density to zero over
    one further spacing. 'phase' orients real standing waves coherently
    over energy. The principal value integral of each hat is analytic.
    """

    def __init__(self, energy, phase):
        e = np.asarray(energy)
        p = np.asarray(phase)
        if (
            not np.isrealobj(e)
            or not np.isrealobj(p)
            or e.ndim != 1
            or e.shape != p.shape
            or len(e) < 3
            or not np.isfinite(e).all()
            or e[0] <= 0
            or not np.all(np.diff(e) > 0)
            or not (abs(p) == 1).all()
        ):
            raise ValueError(
                "require ordered positive real nodes and standing-wave signs"
            )
        self.nodes = np.r_[e, 2 * e[-1] - e[-2]]
        self.spacing = np.diff(self.nodes)
        self.scale = p / np.sqrt(np.gradient(e))

    def factors(self, kinetic):
        """Real PV weights and coherent two-column width factors.

        Exactly at a density knot use lim x log|x| = 0. The two width
        columns are the linear amplitude and its interpolation remainder.
        Their Gram at equal energy is the same convex density as the PV.
        Distinct parent energies use common oriented standing waves.
        """
        t = np.asarray(kinetic)
        if (
            t.ndim != 1
            or not np.isrealobj(t)
            or not np.isfinite(t).all()
            or np.any(t >= self.nodes[-2])
        ):
            raise ValueError("invalid or unresolved channel energies")
        g = np.zeros((len(t), 2, len(self.scale)))
        pv = np.zeros((len(t), len(self.scale)))
        opened = np.flatnonzero(t > 0)
        if not len(opened):
            return pv, g
        x = t[opened]
        d = self.nodes[None, :] - x[:, None]
        h = d * np.log(np.abs(d), where=d != 0, out=np.zeros_like(d))
        c = np.diff(h, axis=1) / self.spacing - 1.0
        pv[opened] = np.diff(np.column_stack((np.log(x), c)), axis=1)
        i = np.maximum(0, np.searchsorted(self.nodes, x) - 1)
        alpha = np.maximum(0.0, (x - self.nodes[i]) / self.spacing[i])
        b = np.sqrt(alpha * (1 - alpha))
        g[opened, 0, i] = 1 - alpha
        g[opened, 0, i + 1] = alpha
        g[opened, 1, i] = b
        g[opened, 1, i + 1] = -b
        return pv * self.scale**2, g * (self.scale * np.sqrt(2 * np.pi))

    def matrix(self, kinetic, amplitudes, *, spectator=None):
        """Removal-energy matrix and Auger full width in the parent CI basis.

        Inputs are signed box amplitudes per parent or one scalar spectator
        channel times an orthogonal projector onto its hole. The real part
        is symmetrized at the two external parent energies. Only open
        channels enter, leaving closed terms to the caller.
        """
        n = len(kinetic)
        v = np.asarray(amplitudes)
        if (
            v.shape != (n if spectator is None else 1, len(self.scale))
            or not np.isrealobj(v)
            or not np.isfinite(v).all()
        ):
            raise ValueError("wrong signed parent amplitudes")
        pv, g = self.factors(kinetic)
        y = np.einsum("icn,in->ic", g, np.broadcast_to(v, pv.shape))
        gamma = y @ y.T
        if spectator is None:
            a = (pv * v) @ v.T
        else:
            p = np.asarray(spectator)
            if (
                p.shape != (n, n)
                or not np.isrealobj(p)
                or not np.allclose(p, p.T, atol=1e-10, rtol=0)
                or not np.allclose(p @ p, p, atol=1e-10, rtol=0)
            ):
                raise ValueError("spectator closure needs a real orthogonal projector")
            a = (pv @ (v[0] ** 2))[:, None] * p
            gamma *= p
        return np.array([-(a + a.T) / 2, gamma])
