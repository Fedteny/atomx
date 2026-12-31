"""Coherent electric sources for an s core in an orbital crystal basis."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from atomx.embedding.impurity import _soc_matrix


def electric_s_core(lower_j: ArrayLike, higher_j: ArrayLike) -> NDArray[np.complex128]:
    """Recouple signed E1 or E2 radial channels before a spin-resolved solve.

    Each input has shape (..., 2L+1), in complex Condon-Shortley harmonics
    m = -L,...,L. Supply <bra|m, radial_j> for the same orbital bras, with
    j = L-1/2 (kappa = L) and L+1/2 (kappa = -L-1), respectively.
    Use radial_eL amplitudes, not reduced matrix elements or intensities.
    Include any bra conjugation and basis metric upstream. Both channels
    must have the same units, radial phase convention and energy reference.

    Output axes are (..., q=-L,...,L, initial spin, electron spin), both
    spins ordered (+1/2, -1/2). These are amplitudes, not hole time-reversal
    phases. For C^L_q include the common 1/sqrt(2L+1) externally, along
    with photon factors, polarization and any core occupation weights.
    No spin sum or average is applied. The map commutes with propagation
    on the leading axes only if the same linear map acts on both channels
    and all magnetic and spin components.
    """
    lo, hi = np.asarray(lower_j), np.asarray(higher_j)
    if lo.shape != hi.shape or not lo.size or lo.shape[-1:] not in ((3,), (5,)):
        raise ValueError("expected matched E1 or E2 orbital channels")
    if any(a.dtype.kind not in "fiuc" or not np.isfinite(a).all() for a in (lo, hi)):
        raise ValueError("expected finite radial amplitudes")

    # 2 L.S has eigenvalues -(L+1) and L. The projectors are in the
    # interleaved (m, spin) order, acting on |q, initial spin>.
    n = lo.shape[-1]
    ell = n // 2
    eye = np.eye(2 * n)
    upper = (_soc_matrix(2.0, l=ell) + (ell + 1) * eye) / n
    with np.errstate(over="raise", invalid="raise"):

        def apply(data, projector):
            return np.einsum(
                "...m,msqt->...qts",
                data.astype(np.complex128, copy=False),
                projector.reshape(n, 2, n, 2),
            )

        result = apply(lo, eye - upper) + apply(hi, upper)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite spin source")
    return result
