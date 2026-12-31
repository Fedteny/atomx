"""Constrained static direct-RPA reaction on local and transfer excitations."""

import numpy as np
from scipy.linalg import solve


def transfer_reaction(boo, bvv, ligand, gaps):
    """Static neutral polarization, for real spatial orbitals in Hartree.

    Occupied indices include all *fragment* ligand and local hole channels,
    particle indices all explicit acceptors. Ligand polarization pairs must
    exclude these explicit excitations. The independent bath approximation
    freezes the ground-state occupation factors. No vertex exchange.

    Returns the full spin-free correction, the particle-only fragment
    reaction for a hole with zero density on this fragment, and the relative
    solve residual. Use instead of a local reaction, never add both.
    """
    if (
        any(
            v.ndim != 3 or np.iscomplexobj(v) or not np.isfinite(v).all()
            for v in (boo, bvv, ligand)
        )
        or np.iscomplexobj(gaps)
        or not np.isfinite(gaps).all()
    ):
        raise ValueError("real finite RI input required")
    q, h, v = len(boo), boo.shape[1], bvv.shape[1]
    if (
        not min(q, h, v, gaps.size)
        or boo.shape != (q, h, h)
        or bvv.shape != (q, v, v)
        or ligand.shape != (q, *gaps.shape)
        or not (gaps > 0).all()
        or any(
            not np.allclose(b, b.swapaxes(1, 2), rtol=0, atol=1e-10) for b in (boo, bvv)
        )
    ):
        raise ValueError("asymmetric charge products or invalid response space")
    weights = ligand.reshape(q, -1) / np.sqrt(gaps.ravel())
    gram = weights @ weights.T
    charges = np.column_stack((boo.reshape(q, -1), bvv.reshape(q, -1)))
    kernel = np.eye(q) + 4 * gram
    rhs = gram @ charges
    fields = solve(kernel, rhs, assume_a="pos")
    error = np.linalg.norm(kernel @ fields - rhs) / max(np.linalg.norm(rhs), 1e-15)
    if not error < 1e-9:
        raise ArithmeticError("unresolved static response")
    # Expand the two opposite charges only after solving in the RI space.
    hole = fields[:, : h * h].reshape(q, h, h)
    particle = fields[:, h * h :].reshape(q, v, v)
    eh = np.einsum("pij,pjk->ik", boo, hole, optimize=True)
    ef = np.einsum("pij,pjk->ik", bvv, particle, optimize=True)
    pair = boo.reshape(q, -1).T @ particle.reshape(q, -1)
    mixed = pair.reshape(h, h, v, v).transpose(1, 2, 0, 3).reshape(h * v, h * v)
    first = np.kron(eh.T, np.eye(v)) + np.kron(np.eye(h), ef) - 2 * mixed
    return -(first + first.T), -(ef + ef.T), error
