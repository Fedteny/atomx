"""Dispersive ligand relaxation for a local neutral hole-particle excitation.

All inputs use Hartree, real spatial orbitals and Coulomb-whitened auxiliary
integrals. The correction replaces the static reaction on the same pairs. The
reference energy is the lowest eigenvalue of the supplied local Hamiltonian.
"""

import numpy as np
from scipy.linalg import solve


def _sandwich(kernel, propagator, holes, particles):
    """Sum Q[p] G Q[q] K[p,q] over both charges, preserving spin coherences.

    The input kernel is contracted on both sides with (hole, particle) RI
    columns, before expanding identity matrices. Equal spins at each vertex do
    not imply equal spins at opposite ends of the propagator.
    """
    n, m = holes, particles
    h = n * n
    size = len(propagator) // (n * m)
    g = propagator.reshape(size, n, m, size, n, m)
    pp = kernel[h:, h:].reshape(m, m, m, m)
    hh = kernel[:h, :h].reshape(n, n, n, n)
    hp = kernel[:h, h:].reshape(n, n, m, m)
    # Real symmetric orbital product matrices, with the hole transposed.
    result = np.einsum("acdb,sictjd->siatjb", pp, g, optimize=True)
    result += np.einsum("kilj,skatlb->siatjb", hh, g, optimize=True)
    cross = np.einsum("kidb,skatjd->siatjb", hp, g, optimize=True)
    return (
        result.reshape(propagator.shape)
        - cross.reshape(propagator.shape)
        - cross.reshape(propagator.shape).T
    )


def dispersive_reaction(boo, bvv, ligand, gaps, local, *, nodes=32):
    """Second-order neutral charge response with direct-RPA ligand modes.

    local is in spin, hole, particle order and excludes any static reaction.
    Ligand transitions must exclude the explicit donor-to-f channels. Joint
    propagation is exact for the supplied bare local matrix in this order.
    The output is the Hermitian subthreshold self-energy at min eig(local),
    together with its instantaneous limit, both in the input representation.
    """
    if any(
        np.iscomplexobj(a) or not np.isfinite(a).all()
        for a in (boo, bvv, ligand, gaps, local)
    ):
        raise ValueError("finite real density integrals and Hamiltonian required")
    if (
        boo.ndim != 3
        or bvv.ndim != 3
        or ligand.ndim != 3
        or local.ndim != 2
        or not isinstance(nodes, int)
        or nodes < 2
    ):
        raise ValueError("invalid charge space or quadrature")
    p, n, m = len(ligand), boo.shape[1], bvv.shape[1]
    if (
        min(n, m, p, ligand.size) == 0
        or local.shape != (len(local), len(local))
        or len(local) not in (n * m, 4 * n * m)
        or boo.shape != (p, n, n)
        or bvv.shape != (p, m, m)
        or gaps.shape != ligand.shape[1:]
        or not (gaps > 0).all()
        or any(np.max(abs(x - x.swapaxes(-1, -2))) > 1e-10 for x in (boo, bvv, local))
    ):
        raise ValueError("inconsistent local charge, gap or Hamiltonian")
    d = gaps.ravel()
    b = ligand.reshape(p, -1)
    fields = np.column_stack([boo.reshape(p, -1), bvv.reshape(p, -1)])
    eye = np.eye(p)

    def susceptibility(nu):
        work = b * np.sqrt(d / (d**2 + nu**2))
        gram = work @ work.T
        rhs = gram @ fields
        matrix = eye + 4 * gram
        x = solve(matrix, rhs, assume_a="pos")
        if np.linalg.norm(matrix @ x - rhs) > 1e-9 * max(np.linalg.norm(rhs), 1e-15):
            raise ArithmeticError("direct-RPA residual")
        chi = fields.T @ x
        return (chi + chi.T) / 2

    poles, u = np.linalg.eigh(local)
    delta = poles - poles[0]
    x, w = np.polynomial.legendre.leggauss(nodes)
    theta = (x + 1) * np.pi / 4
    scale = d.min()
    static = susceptibility(0)
    instantaneous = -2 * _sandwich(static, np.eye(len(local)), n, m)
    # Integrate the Lorentzian against chi(i*nu)-chi(0). The constant
    # contributes analytically, including a degenerate reference eigenspace.
    result = instantaneous.copy()
    for angle, weight in zip(theta, w, strict=True):
        nu = scale * np.tan(angle)
        factor = weight * scale / np.cos(angle) ** 2
        propagation = (u * (delta / (delta**2 + nu**2))) @ u.T
        result -= factor * _sandwich(susceptibility(nu) - static, propagation, n, m)
    if np.max(abs(result - result.T)) > 1e-9:
        raise ArithmeticError("non-Hermitian ligand reaction")
    return (result + result.T) / 2, instantaneous
