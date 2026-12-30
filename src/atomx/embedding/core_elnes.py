"""Finite momentum core-loss and dipole vertices for a filled p shell.

Localized core at the origin, normalized radial large component P(r)=rR(r),
scalar PW final states, length gauge. Project the same p shell out of the
final states before applying exp(-iQ.r). No spin polarization, small
component, PAW reconstruction or coupling between different core holes.
Momenta in inverse bohr, volume in bohr^3.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn


def _directions(x):
    k = np.linalg.norm(x, axis=-1)
    u = x / np.where(k == 0, 1, k)[..., None]
    return k, u


class CoreP:
    """Radial PW transform for px,py,pz including the full density operator."""

    def __init__(self, r, weights, p, kmax, step=0.005):
        r, weights, p = map(np.asarray, (r, weights, p))
        if (
            r.ndim != 1
            or weights.shape != r.shape
            or p.shape != r.shape
            or np.iscomplexobj(p)
        ):
            raise ValueError("expected one real radial large component")
        if np.any(r < 0) or np.any(weights <= 0) or kmax <= 0 or step <= 0:
            raise ValueError("invalid radial quadrature or transform domain")
        norm = weights @ (p * p)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("zero or invalid core norm")
        p = p / np.sqrt(norm)
        self.r = r
        self.prob = weights * p**2
        k = np.linspace(0, kmax, int(np.ceil(kmax / step)) + 1)
        # j1(kr)/k is regular and even at the origin.
        f = np.empty_like(k)
        f[0] = weights @ (p * r**2) / 3
        for start in range(1, len(k), 128):
            sl = slice(start, start + 128)
            f[sl] = (spherical_jn(1, k[sl, None] * r) @ (weights * r * p)) / k[sl]
        self.radial = CubicSpline(
            k, f, bc_type=((1, 0.0), "not-a-knot"), extrapolate=False
        )

    def _overlap(self, gk):
        k = np.linalg.norm(gk, axis=1)
        f = self.radial(k)
        if not np.isfinite(f).all():
            raise ValueError("momentum outside radial table")
        return 1j * np.sqrt(12 * np.pi) * gk * f[:, None]

    def vertex(self, bands, gk, volume, q):
        """<p_i|exp(-iQ.r)(1-P_p)|band> as [band,i] complex amplitudes."""
        q = np.asarray(q, float)
        if q.shape != (3,) or volume <= 0:
            raise ValueError("expected Cartesian Q and positive volume")
        t, u = _directions(q)
        # Core-core form factor: isotropic and quadrupolar terms.
        j0 = self.prob @ spherical_jn(0, t * self.r)
        j2 = self.prob @ spherical_jn(2, t * self.r)
        form = (j0 + j2) * np.eye(3) - 3 * j2 * np.outer(u, u)
        return (
            bands @ (self._overlap(gk - q) - self._overlap(gk) @ form) / np.sqrt(volume)
        )

    def dipole(self, bands, gk, volume):
        """<p_i|r_j|band>, shape [band,i,j]. Core-core dipole vanishes."""
        k, u = _directions(gk)
        f = self.radial(k)
        if not np.isfinite(f).all() or volume <= 0:
            raise ValueError("invalid momentum or volume")
        grad = (
            f[:, None, None] * np.eye(3)
            + self.radial(k, 1)[:, None, None] * gk[:, :, None] * u[:, None, :]
        )
        return np.sqrt(12 * np.pi / volume) * np.einsum("bg,gij->bij", bands, grad)


def partial_wave_vertices(r, p, lmax, directions, qgrid):
    """Cu 2p operators for scalar muffin-tin coefficients R_lm(r) in complex Y_lm.

    Return kernels [q,axis,p,r,lm] including dr and r² for contraction
    without conjugation with the ket coefficients. Zero q denotes the
    length dipole, q>0 the projected density operator used in CoreP.
    The normalized large component and projection are confined to the
    supplied muffin tin. No interstitial tail or lower Dirac component.
    """
    from scipy.integrate import lebedev_rule, simpson
    from scipy.special import eval_legendre, sph_harm_y

    r, p, directions, qgrid = map(np.asarray, (r, p, directions, qgrid))
    if (
        r.ndim != 1
        or len(r) < 3
        or np.any(np.diff(r) <= 0)
        or r[0] < 0
        or p.shape != r.shape
        or np.iscomplexobj(p)
        or not 1 <= lmax <= 8
        or directions.ndim != 2
        or directions.shape[1] != 3
        or not np.allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-12, rtol=0)
        or qgrid.ndim != 1
        or np.any(qgrid < 0)
        or not all(np.isfinite(x).all() for x in (r, p, qgrid))
    ):
        raise ValueError("invalid muffin-tin mesh, p shell, direction or momentum")
    dr = simpson(np.eye(len(r)), x=r)
    norm = dr @ (p * p)
    if norm <= 0:
        raise ValueError("zero or invalid p norm")
    p = p / np.sqrt(norm)
    # Only L <= lmax+1 contributes by the angular triangle rule.
    # Lebedev order 19 exactly integrates degree <= 1+8+9.
    xyz, w = lebedev_rule(19)
    angles = np.arccos(xyz[2]), np.arctan2(xyz[1], xyz[0])
    y = np.stack(
        [sph_harm_y(l, m, *angles) for l in range(lmax + 1) for m in range(-l, l + 1)],
        axis=1,
    )
    core = np.sqrt(3 / (4 * np.pi)) * xyz * w
    base = core @ y
    order = np.arange(lmax + 2)
    pol = eval_legendre(order[:, None, None], (directions @ xyz)[None])
    angular = (pol[:, :, None, :] * core) @ y
    pp = angular @ base.conj().T
    result = []
    for q in qgrid:
        if q == 0:
            kernel = r[:, None, None, None] * angular[1]
        else:
            radial = ((2 * order + 1) * (-1j) ** order)[:, None] * spherical_jn(
                order[:, None], q * r
            )
            kernel = np.tensordot(radial.T, angular, axes=1)
            form = np.tensordot(radial @ (dr * p**2), pp, axes=1)
            kernel -= form @ base
        result.append(kernel.transpose(1, 2, 0, 3) * (dr * r * p)[:, None])
    return np.array(result)
