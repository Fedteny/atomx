"""Paired momentum integration for connected LQSGW, in Hartree units.

Frequency, matrix, optical and residual conventions match periodic_feedback.
No point group assumption. One inverse dielectric calculation serves q and
-q after verification of the complete physical vertex, including wraps.
"""

import numpy as np
from scipy import linalg as la

from atomx.methods import periodic_gw as gw
from atomx.methods.periodic_induced import _pairs


def _rotate(q, u):
    nk, nb, _, ng = q.vertex.shape
    y = gw._adj(u[q.partner]) @ q.vertex.reshape(nk, nb, nb * ng)
    a = y.reshape(nk, nb, nb, ng).swapaxes(2, 3).reshape(nk, nb * ng, nb)
    return np.ascontiguousarray((a @ u).reshape(nk, nb, ng, nb).swapaxes(2, 3))


def _reduce(t, y):
    """Sum over internal bands and fields, retaining both external legs."""
    nk, _, nb, _ = t.shape
    a = t.swapaxes(1, 2).reshape(nk, nb, -1)
    b = y.swapaxes(2, 3).reshape(nk, -1, nb)
    return a.conj() @ b


def _integrals(t, wc, a, iw, weight, o):
    nk, nb, _, ng = t.shape
    g = 1 / (a[None] + iw[:, None, None])
    # Combine static analytic, contour and differentiated-contour terms
    # before multiplying external band matrices.
    f = np.empty((2, len(wc), nk, nb), complex)
    f[0, 0] = -0.5 * np.sign(a)
    f[1, 0] = 0
    f[0, 1:] = -g * weight[:, None, None]
    f[1, 1:] = -g * f[0, 1:]
    block = (
        f.transpose(0, 2, 3, 1).reshape(-1, len(wc)) @ wc.reshape(len(wc), -1)
    ).reshape(2, nk, nb, ng, ng)
    return (
        -_reduce(t[:, :o], t[:, :o]),
        _reduce(t, t @ block[0]),
        _reduce(t, t @ block[1]),
    )


def _update(model, h, links, groups, grid):
    e, u = np.linalg.eigh(h)
    o = model.nocc
    lo, hi = e[:, o - 1].max(), e[:, o].min()
    if hi <= lo:
        raise ValueError("gap closed")
    mu = (lo + hi) / 2
    scale = np.sqrt((hi - lo) * (e.max() - e.min()))
    iw = scale * grid[0]
    weights = scale * grid[1]
    probe = np.r_[0j, iw]
    d = links.dipole(model, u)
    terms = np.zeros((3, *h.shape), complex)
    for q, multiplicity in groups:
        p = q.partner
        t = _rotate(q, u)
        w = gw._dielectric(model, q, t, e, d, probe, batch=True)
        w[1:] -= w[:1]
        w[0] -= np.eye(t.shape[-1])
        terms += _integrals(t, w, mu - e[p], iw, weights, o)
        if multiplicity == 2:
            # Reorder both fields in the reverse contraction identically.
            # chi(-q,iw) = conj(chi(q,iw)) in this order; all signs retained.
            back = np.argsort(p)
            rev = np.ascontiguousarray(t[back].conj().swapaxes(1, 2))
            terms += _integrals(rev, w.conj(), mu - e[back], iw, weights, o)
    sx, sc, slope = gw._herm(terms)
    sx = u @ sx @ gw._adj(u)
    sc = u @ sc @ gw._adj(u)
    eye = np.eye(e.shape[1])
    s, v = np.linalg.eigh(eye - slope)
    if s.min() < 1 - 1e-8:
        raise ArithmeticError("noncausal slope or unresolved contour")
    z = u @ ((v / np.sqrt(s[:, None, :])) @ gw._adj(v)) @ gw._adj(u)
    vh = gw._hartree(model, u)
    gw._check_herm(vh, "Hartree")
    core = (model.energies[:, :, None] - mu) * eye - model.vxc + vh + sx + sc
    return gw.Update(gw._herm(mu * eye + z @ core @ z), z @ z, sx, sc, vh, float(mu))


def solve(model, *, links, nodes=32, tol=1e-10, maxiter=80):
    """Full-step six-vector extrapolation with an unmixed residual test."""
    if (
        type(nodes) is not int
        or nodes < 2
        or type(maxiter) is not int
        or maxiter < 1
        or not 0 < tol < 1
    ):
        raise ValueError("invalid solution controls")
    x, w = np.polynomial.legendre.leggauss(nodes)
    grid = 1j * (1 + x) / (1 - x), 2 * w / (np.pi * (1 - x) ** 2)
    groups = tuple(_pairs(model.transfers, True))
    h = model.energies[:, :, None] * np.eye(model.energies.shape[-1])
    past = []
    history = []
    for _ in range(maxiter):
        out = _update(model, h, links, groups, grid)
        delta = out.h - h
        history.append(float(la.norm(delta, axis=(1, 2)).max()))
        if history[-1] < tol:
            return gw.FixedPoint(h, out, tuple(history))
        diff = np.ascontiguousarray(delta, dtype=complex).view(float).ravel()
        h = out.h
        if past:
            a = np.stack([p[0] - diff for p in past])
            weights = la.lstsq(a.T, -diff, lapack_driver="gelsy")[0]
            h = gw._herm(
                h + np.tensordot(weights, np.stack([p[1] - h for p in past]), axes=1)
            )
        past = (past + [(diff, out.h)])[-5:]
    raise ArithmeticError(f"unconverged paired LQSGW fixed point {history[-3:]}")
