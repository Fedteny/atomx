"""Zero-transfer limit of the periodic induced term without internal mode pairs."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

from atomx.methods import periodic_feedback as pf
from atomx.methods import periodic_gw as gw
from atomx.methods import periodic_induced as ind


def _integrate(r, a, b, gap, order):
    """Field-space derivative, simultaneously build both time orders."""
    x, w = np.polynomial.legendre.leggauss(order)
    scale = np.sqrt(np.min(abs(gap)) * np.max(abs(gap)))
    freq = scale * (1 + x) / (1 - x)
    weights = 2 * scale * w / (np.pi * (1 - x) ** 2)
    rank, nt, ng = a.shape
    tangent = np.concatenate((a, b), axis=0).transpose(1, 0, 2).reshape(nt, -1)
    coef = gw._adj(tangent)
    total = np.zeros((rank, rank), complex)
    for f, weight in zip(freq, weights, strict=True):
        line = np.sign(gap) / (1j * f - gap)
        forward = line[:, None] * r
        inv = np.linalg.inv(np.eye(ng) - gw._adj(r) @ forward)
        # r†D(ν) a + b†D(ν)r has two *different* signed legs.
        left = (coef @ forward).reshape(2, rank, ng, ng)
        right = gw._adj((coef @ (line.conj()[:, None] * r)).reshape(2, rank, ng, ng))
        p = inv @ (right[0] + left[1])
        q = inv @ (right[1] + left[0])
        total -= weight * 0.5 * np.einsum("xij,yji->xy", q, p)
    return gw._herm(total)


@dataclass(frozen=True)
class Static:
    parent: gw.Optical
    optical: gw.Optical
    kernels: tuple


def solve(model, h, *, links, orders=(24, 40), tol=1e-8, max_bytes=2**31):
    """Add only the converged induced part at zero external frequency.

    Use a fixed orthonormal frame on the three singlet dipole columns.
    Real internal frequencies are integrated on the imaginary axis. No
    dynamical satellites are represented by the resulting TDA spectrum.
    """
    if not (
        len(orders) >= 2
        and all(type(i) is int and i >= 2 for i in orders)
        and np.min(np.diff(orders)) > 0
        and 0 < tol < 1
    ):
        raise ValueError("require increasing quadrature orders and finite tolerance")
    parent = pf.optical(model, h, links=links, max_bytes=max_bytes)
    basis, s = la.polar(parent.source)
    if np.linalg.eigvalsh(s)[0] < 1e-12:
        raise ValueError("three independent optical directions required")
    e, u = np.linalg.eigh(h)
    d = links.dipole(model, u)
    o = model.nocc
    x = basis.T.reshape(3, len(e), e.shape[1] - o, o)
    kernels = np.zeros((len(orders), 3, 3), complex)
    for q, mult in ind._pairs(model.transfers, True):
        gap = ind._transition(e[q.partner, :, None] - e[:, None, :], o)
        axes = (0, 1, 2) if q.head is not None else (None,)
        for axis in axes:
            r, a, b = ind._legs(model, q, u, d, x, links, axis)
            for i, order in enumerate(orders):
                kernels[i] += mult * _integrate(r, a, b, gap, order) / len(axes)
    if not np.max(abs(kernels[-1] - kernels[-2])) < tol:
        raise ArithmeticError("unconverged zero-transfer integral")
    mat = parent.h + (basis @ kernels[-1]) @ gw._adj(basis)
    gw._check_herm(mat, "static induced TDA")
    w, v = la.eigh(mat, driver="evd")
    if w[0] <= 0:
        raise ArithmeticError("unstable static induced response")
    strength = np.sum(abs(gw._adj(v) @ parent.source) ** 2, axis=1)
    err = float(np.max(la.norm(mat @ v - v * w, axis=0)))
    return Static(
        parent, gw.Optical(w, strength, mat, parent.source, err), tuple(kernels)
    )
