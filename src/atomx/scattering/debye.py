"""Correlated Debye disorder for monatomic isotropic EXAFS paths.

Defaults are for fcc Cu (a = 3.615 Å) at 293 K. The input Debye temperature
is independent of the target spectrum. This displacement model retains
zero-point motion and correlations across every pair of path vertices.
"""

import numpy as np
from scipy.integrate import quad_vec

from atomx.constants import units

_CU_DENSITY = 4 / 3.615**3
_HBAR2_OVER_U_KB = units._hbar**2 * 1e20 / (units._amu * units._k)  # Å² K


def _as_real(value):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError("expected finite real values")
    return data.astype(float, copy=False)


def correlated_debye_msrd(
    distance_A,
    *,
    temperature_K=293.0,
    theta_K=343.0,
    mass_u=63.546,
    density_A3=_CU_DENSITY,
):
    """Projected mean-square relative displacement (Å²) for one or more pairs.

    The input separation is in Å, density_A3 is atoms per Å³ and mass_u
    is one atom's mass, not the reduced mass. At T = 0 only the zero-point
    term survives. To omit disorder entirely, omit the Debye factor.
    """
    r = _as_real(distance_A)
    params = _as_real([temperature_K, theta_K, mass_u, density_A3])
    if (
        params.shape != (4,)
        or params[0] < 0
        or np.any(params[1:] <= 0)
        or np.any(r < 0)
    ):
        raise ValueError("require R, T >= 0 and strictly positive Θ, mass and density")
    t, theta, mass, density = params
    lengths, inverse = np.unique(r.ravel(), return_inverse=True)
    if not lengths.size:
        return r.copy()
    kd_r = (6 * np.pi**2 * density) ** (1 / 3) * lengths

    def integrand(x):
        # Pair difference of two single-component covariances, evaluated
        # together to preserve the R² limit even for coincident sites.
        z = x * kd_r
        small = z < 0.01
        z2 = z[small] ** 2
        delta = 1 - np.sinc(z / np.pi)
        delta[small] = z2 * (1 / 6 - z2 * (1 / 120 - z2 / 5040))
        thermal = x if t == 0 else x / np.tanh(theta * x / (2 * t))
        return thermal * delta

    integral, _, info = quad_vec(
        integrand, 0.0, 1.0, epsabs=1e-14, epsrel=1e-12, full_output=True
    )
    if not info.success:
        raise ArithmeticError(f"Debye integral failed: {info.message}")
    result = 3 * _HBAR2_OVER_U_KB / (mass * theta) * integral[inverse].reshape(r.shape)
    return result.item() if r.ndim == 0 else result


def correlated_debye_path_msrd(positions_A, **conditions):
    """Variance (Å²) of the linearized half-length of a closed EXAFS path.

    Supply an (n, 3) array of vertices in Å, omitting the final return to
    the starting vertex. Non-adjacent repeated sites share one displacement.
    Keyword arguments are those of :func:`correlated_debye_msrd`.
    The phase-only Gaussian damping of this path is exp(-2 k² variance).
    """
    xyz = _as_real(positions_A)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        raise ValueError("a path requires at least two 3D vertices")
    _, weights = _path_weights(xyz)
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    return float(np.sum(weights * correlated_debye_msrd(distances, **conditions)))


def _path_weights(xyz):
    """Leg lengths and coefficients of pair MSRD for one or many closed paths."""
    legs = np.roll(xyz, -1, axis=-2) - xyz
    lengths = np.linalg.norm(legs, axis=-1)
    if np.any(lengths == 0):
        raise ValueError("zero-length path leg, omit the final return vertex")
    directions = legs / lengths[..., None]
    gradient = (np.roll(directions, 1, axis=-2) - directions) / 2
    # g_i = d(sum of leg lengths / 2) / dr_i. Since sum_i g_i = 0,
    # C_ij = C(0) - MSRD_ij / 2 contributes only its second term.
    return lengths, -0.5 * (gradient @ gradient.swapaxes(-1, -2))
