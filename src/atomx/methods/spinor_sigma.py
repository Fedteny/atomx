"""Nonlocal correlation self-energy in one external kappa block."""

from dataclasses import dataclass

import numpy as np

from atomx.angular.coefficients import reduced_C_jj
from atomx.methods import spinor_gw as gw


@dataclass(frozen=True)
class SelfEnergy:
    """Retarded matrix in the parent radial basis, with poles off the sample."""

    reference: gw.Reference
    indices: tuple
    frequency: complex
    sigma: np.ndarray
    derivative: np.ndarray


def matrix(ref, indices, z, *, tile=64):
    """Compute Σc and dΣc/dz without diagonalizing in the external space.

    External spinors must all have the same kappa. Contract the signed
    residues in intermediate-state tiles. Internal states and the screening
    expansion are exactly those of ref. Real z requires a regular resolvent.
    """
    indices = tuple(indices)
    z = complex(z)
    if not np.isfinite(z) or z.imag < 0 or type(tile) is not int or tile < 1:
        raise ValueError("invalid retarded frequency or tile size")
    if (
        not indices
        or any(type(i) is not int or i < 0 or i >= len(ref.keys) for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("invalid external indices")
    orders = [p[1] for p in ref.keys]
    order = orders[indices[0]]
    if any(orders[i] != order for i in indices):
        raise ValueError("different kappa sectors")
    sigma = np.zeros((len(indices),) * 2, dtype=complex if z.imag else float)
    derivative = np.zeros_like(sigma)
    for k in range(max(map(abs, orders[: ref.nocc])) + max(map(abs, orders))):
        data = gw._mode_fields(ref, k)
        if data is None:
            continue
        _, mode, fields, _ = data
        angular = np.array([reduced_C_jj(order, m, k) for m in orders]) / np.sqrt(
            2 * abs(order)
        )
        states = np.flatnonzero(angular)
        for start in range(0, len(states), tile):
            ms = states[start : start + tile]
            a = np.stack([gw._vertices(ref, i, ms, fields) for i in indices])
            v = (a * angular[ms, None]).reshape(len(indices), -1)
            poles = ref.energies[ms, None] + np.where(
                ms[:, None] < ref.nocc, -mode.omega, mode.omega
            )
            delta = (z if z.imag else z.real) - poles.ravel()
            if np.any((delta == 0) & (v != 0).any(axis=0)):
                raise ValueError("singular self-energy")
            q = np.divide(
                v, delta, out=np.zeros_like(v, dtype=sigma.dtype), where=delta != 0
            )
            sigma += q @ v.T
            derivative -= q @ q.T
    if not all(
        np.isfinite(x).all() and np.allclose(x, x.T, rtol=1e-11, atol=1e-10)
        for x in (sigma, derivative)
    ):
        raise ArithmeticError("invalid correlation matrix")
    return SelfEnergy(ref, indices, z, sigma, derivative)
