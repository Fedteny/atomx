"""Small residual-ion multiplets in real, channel-dependent Dirac interiors."""

import numpy as np
from scipy.linalg import eigh

from atomx.constants import C_SQ, C
from atomx.numerics.shooting.dirac_coulomb import dirac_coulomb_outgoing


def coupled_response(blocks, metric, release, sources, charge):
    """Real shift and full width (Ha) for a signed source in open channels.

    All OpenBlocks share a basis, metric, occupied complement and kappa.
    release is the full symmetric release-energy matrix in the original
    channel coordinates. Each block has its own interior field. Interchannel
    mixing is purely through release. Outside, all channels have the same
    Coulomb charge. Both branches enter the surface update. As in OpenBlock
    remove the interior sea from the regular part only. Reject inner poles.
    """
    if not blocks:
        raise ValueError("no channels")
    first = blocks[0]
    n, m = first.vectors.shape
    count = len(blocks)
    if (
        metric.shape != (n, n)
        or release.shape != (count, count)
        or sources.shape != (n, count)
        or any(
            not np.isrealobj(a) or not np.isfinite(a).all()
            for a in (metric, release, sources)
        )
        or np.max(abs(release - release.T)) > 1e-10
        or np.max(abs(metric - metric.T)) > 1e-10
    ):
        raise ValueError("incompatible real channel inputs")
    k, r = first.kappa, first.radius
    ts, u = np.linalg.eigh(release)
    if ts[0] <= 0 or ts[-1] >= C_SQ / 2:
        raise ValueError("need open positive thresholds below the sea separation")
    flux = []
    for t in ts:
        p, q = dirac_coulomb_outgoing(t, k, charge, r)
        flux.append(C * q / p - k / (2 * r))
    surface = np.zeros((count * m, count))
    vector = np.empty(count * m)
    h = np.zeros((count * m, count * m), order="F")
    for i, block in enumerate(blocks):
        if (
            block.kappa != k
            or block.radius != r
            or block.vectors.shape != (n, m)
            or block.energies.shape != (m,)
            or block.surface.shape != (m,)
            or not 0 <= block.gram < 1e-7
            or not 0 <= block.overlap < 1e-8
        ):
            raise ValueError("incompatible channel basis")
        ix = slice(i * m, (i + 1) * m)
        surface[ix, i] = block.surface
        vector[ix] = block.vectors.T @ sources[:, i]
        np.fill_diagonal(h[ix, ix], block.energies - release[i, i])
        for j in range(i):
            if release[i, j]:
                sub = slice(j * m, (j + 1) * m)
                overlap = block.vectors.T @ (metric @ blocks[j].vectors)
                if not np.max(abs(np.sum(overlap**2, axis=0) - 1)) < 1e-6:
                    raise ValueError("different radial complements")
                h[ix, sub] = -release[i, j] * overlap
    # eigh reads the lower triangle. Apply the boundary in the ionic
    # eigenchannels only after the inner rotations.
    if np.any(np.tril(release, -1)):
        e, v = eigh(h, driver="evd", overwrite_a=True)
        a = v.T @ vector
        b = (v.T @ surface) @ u
    else:
        e, a, b = h.diagonal(), vector, surface @ u
    if np.min(abs(e)) < 1e-9:
        raise ArithmeticError("unresolved box pole")
    y = a / e
    rmat = b.T @ (b / e[:, None])
    f = np.asarray(flux)
    rhs = b.T @ y
    trace = np.linalg.solve(np.eye(count) - rmat * f[None, :], rhs)
    g = (a * (e >= -1.5 * C_SQ)) @ y + rhs @ (f * trace)
    width = 2 * (f.imag @ abs(trace) ** 2)
    if not (width >= 0 and abs(2 * g.imag - width) < 1e-8 and np.isfinite(g)):
        raise ArithmeticError("multichannel flux failed")
    return float(g.real), float(width)
