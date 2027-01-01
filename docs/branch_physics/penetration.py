"""Ce:YAG local-field sensitivity. Never select a cutoff from absorption data.

Lengths in bohr. A point ion's squared field is singular at penetration.
Compare partial multipoles with volume-averaged fields of uniform spheres.
These probes pertain only to the 24-spinor model in ce.py.
"""

import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss, legvander

from atomx.methods.csf.crystal_field import _angular, _Y_kq
from atomx.numerics.bspline.evaluate import eval_P, eval_Q
from docs.branch_physics import ce


def partial(r, radius, rank):
    """Legendre components 0..6 of half the square of field ranks 1..rank."""
    if not 1 <= rank <= 6:
        raise ValueError("expected field rank 1 to 6")
    # The maximum degree including the projection is 2*rank+6.
    u, w = leggauss(rank + 4)
    p = legvander(u, 6)
    dp = np.stack([Legendre.basis(l).deriv()(u) for l in range(1, rank + 1)])
    orders = np.arange(1, rank + 1)
    outer = np.maximum(r, radius)
    f = (np.minimum(r, radius) / outer)[:, None] ** orders / (outer * radius)[:, None]
    radial = f * np.where(r[:, None] < radius, -(orders + 1), orders)
    square = (radial @ p[:, 1 : rank + 1].T) ** 2 + (1 - u * u) * (f @ dp) ** 2
    return (square * w @ p) * (2 * np.arange(7) + 1) / 4


def sphere(r, radius, a, order, *, potential):
    """Uniform ball potential or half |R/R³ − (R−r)/max(d,a)³|², d=|R−r|.

    Integrate in separation d to avoid an angular cusp at the surface.
    Subtraction of the central point charge fixes the response energy zero.
    """
    if not 0 < a < radius:
        raise ValueError("sphere must exclude the origin")
    x, w = leggauss(order)
    start, end = abs(r - radius), r + radius
    edge = np.clip(a, start, end)
    out = np.zeros((len(r), 7))
    for lo, hi in ((start, edge), (edge, end)):
        d = lo[:, None] + (hi - lo)[:, None] * (x + 1) / 2
        u = (r[:, None] ** 2 + radius**2 - d * d) / (2 * r[:, None] * radius)
        m = np.maximum(d, a)
        if potential:
            value = np.where(d < a, (3 * a * a - d * d) / (2 * a**3), 1 / m)
        else:
            value = 0.5 * (1 / radius**4 + d * d / m**6) - (radius - r[:, None] * u) / (
                radius**2 * m**3
            )
        jac = (hi - lo) / (2 * r * radius)
        out += np.einsum("ij,ijk,j->ik", value * d, legvander(u, 6), w) * jac[:, None]
    return out * (2 * np.arange(7) + 1) / 2


def project(orbs, bsp, xyz, charge, *, rank=None, a=None, potential=False, order=16):
    """Project an axial kernel for each site in the same normalized jj basis."""
    if (rank is None) == (a is None) or (potential and a is None):
        raise ValueError("choose either partial fields or a finite sphere")
    radii = np.linalg.norm(xyz, axis=1)
    boundaries = radii if a is None else np.r_[radii, radii - a, radii + a]
    knots = np.unique(np.r_[bsp["t"], bsp["tp"], boundaries[boundaries < bsp["t"][-1]]])
    x, w = leggauss(order)
    steps = np.diff(knots) / 2
    r = (knots[:-1, None] + (x + 1) * steps[:, None]).ravel()
    w = (w * steps[:, None]).ravel()
    psi = np.array(
        [[eval_P(p, bsp, r), eval_Q(q, bsp, r)] for p, q in [orbs[k] for k in ce.KEYS]]
    )
    den = np.einsum("ixr,jxr,r->ijr", psi.conj(), psi, w)
    norms = np.sqrt(np.diag(den.sum(axis=-1)))
    den /= norms[:, None, None] * norms[None, :, None]
    unique, back = np.unique(radii, return_inverse=True)
    coeff = np.stack(
        [
            den
            @ (
                partial(r, R, rank)
                if a is None
                else sphere(r, R, a, order, potential=potential)
            )
            for R in unique
        ]
    )[back]
    theta = np.arccos(xyz[:, 2] / radii)
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    q = np.broadcast_to(charge, radii.shape)
    out = np.zeros((len(ce.SPIN), len(ce.SPIN)), complex)
    if potential:
        out += np.eye(len(out)) * np.sum(q / radii)
    rows = np.array([ce.KEYS.index(s[:2]) for s in ce.SPIN])
    for k in range(7):
        c = np.stack([_Y_kq(k, m, theta, phi).conj() for m in range(-k, k + 1)], axis=1)
        b = -q[:, None] * np.sqrt(4 * np.pi / (2 * k + 1)) * c
        v = np.einsum("iab,im->abm", coeff[:, :, :, k], b)
        for i, (_, ki, mi) in enumerate(ce.SPIN):
            for j, (_, kj, mj) in enumerate(ce.SPIN):
                m = (mi - mj) // 2
                if abs(m) <= k:
                    out[i, j] += (
                        _angular(ki, mi, kj, mj, k) * v[rows[i], rows[j], k + m]
                    )
    np.testing.assert_allclose(out, out.conj().T, atol=1e-11, rtol=0)
    if not potential and np.linalg.eigvalsh(out).max() > 1e-11:
        raise ArithmeticError("non-passive response")
    return out
