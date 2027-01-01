"""A posteriori bounds on projecting the *intermediate* Hamiltonian.

For one time order let D be diagonal in the full spectator-mode basis
and A = |E-D| positive at the fixed root energy E in Hartree. Pi projects
onto the antisymmetric sector, Q=I-Pi. Given the source b and q=Q A^-1 b,

 b.T (A^-1 - Pi (Pi A Pi)^-1 Pi) b = q.T (Q A^-1 Q)^-1 q.

Inverses on the right and within Pi act only on the indicated ranges.
This follows by block inversion with Pi and Q. Cauchy-Schwarz gives the
lower bound ||q||^4 / (q.T A^-1 q), and the Schur complement of Pi A Pi
gives the upper bound q.T A q. Only q needs to be retained. Its overall
sign does not affect the result.

These bounds apply to a self-energy quadratic form at one fixed orbital
and energy. They bound neither a root shift nor an optical band position.
"""

import numpy as np


def _branch(distance, q):
    if not (
        np.isfinite(q).all() and np.isfinite(distance).all() and distance.min() > 0
    ):
        raise ValueError("finite amplitudes in an open central pole gap required")
    q = q.reshape(len(q), -1)
    distance = distance.reshape(len(q), -1)
    mass = np.sum(q * q, axis=1)
    denom = np.sum((q * q) / distance, axis=1)
    upper = np.sum((q * q) * distance, axis=1)
    lower = np.divide(mass**2, denom, out=np.zeros_like(denom), where=denom != 0)
    if not (
        np.isfinite(lower).all()
        and np.isfinite(upper).all()
        and np.all((denom > 0) | (mass == 0))
        and np.all(lower <= upper * (1 + 1e-12))
    ):
        raise ArithmeticError("invalid Pauli Schur interval")
    return dict(
        forbidden_tail_norm2=mass.tolist(), min_Ha=lower.tolist(), max_Ha=upper.tolist()
    )


def limits(roots, poles, forbidden, no, nv):
    """Bound Sigma[projected H] minus Sigma[endpoint projection].

    Modes on each spin leg use occupied spectators first, then virtual.
    forbidden[k] is Q applied to the full resolvent tail for central
    state k normalized to one in the external (not star) metric.
    """
    if not (
        no > 0
        and nv > 0
        and roots.ndim == 1
        and roots.size
        and poles.shape == (2 * (no + nv) * no * nv,)
        and forbidden.shape == (len(roots), len(poles))
        and all(z.dtype == np.float64 for z in (roots, poles, forbidden))
    ):
        raise ValueError("expected complete real particle and hole channels")
    d = poles.reshape(2, no + nv, -1)
    v = forbidden.reshape(len(roots), 2, no + nv, -1)
    # Sigma_2h1p is positive, Sigma_2p1h negative in the central gap.
    holes = _branch(roots[:, None, None, None] - d[:, :no], v[:, :, :no])
    particles = _branch(d[:, no:] - roots[:, None, None, None], v[:, :, no:])
    return dict(
        holes=holes,
        particles=particles,
        lower_Ha=np.subtract(particles["min_Ha"], holes["max_Ha"]).tolist(),
        upper_Ha=np.subtract(particles["max_Ha"], holes["min_Ha"]).tolist(),
    )
