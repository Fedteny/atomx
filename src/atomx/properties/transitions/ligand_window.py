"""Positive RIXS line-shape matrices in a prescribed emission subspace."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import eigvalsh


def spectral_matrix(loss, levels, narrow, channels, gamma):
    """Compress the passive retarded spectral measure to photon-weighted columns.

    All energies and both lifetime half widths use the units of loss. In
    the eigenbasis of H, columns of narrow are orthonormal. Their span uses
    gamma[0], its orthogonal complement uses gamma[1]. Columns of channels
    already include any outgoing-photon energy factors. Return matrices K(x)
    such that a coherent source vector v has spectrum v^H K(x) v. No detector
    convolution or normalization is applied here.
    """
    x, e, n, b, g = map(np.asarray, (loss, levels, narrow, channels, gamma))
    if (
        x.ndim != 1
        or e.ndim != 1
        or n.ndim != 2
        or b.ndim != 2
        or g.shape != (2,)
        or any(np.iscomplexobj(z) for z in (x, e, g))
        or any(not np.isfinite(z).all() for z in (x, e, n, b, g))
        or min(len(x), len(e), n.shape[1], b.shape[1]) < 1
        or len(n) != len(e)
        or len(b) != len(e)
        or not 0 < g[0] < g[1]
        or not np.allclose(n.conj().T @ n, np.eye(n.shape[1]), atol=1e-9, rtol=0)
    ):
        raise ValueError("invalid spectral basis, energy, or lifetime operator")
    k = n.shape[1]
    legs = np.column_stack([n, b])
    residues = (legs.conj()[:, :, None] * legs[:, None, :]).reshape(len(e), -1)
    eye = np.eye(k) / (1j * (g[0] - g[1]))
    result = []
    for i in range(0, len(x), 256):
        weights = 1 / (x[i : i + 256, None] - e + 1j * g[1])
        c = (weights @ residues).reshape(len(weights), legs.shape[1], legs.shape[1])
        # Woodbury correction. The two rectangular blocks are generally
        # not Hermitian conjugates at a complex energy.
        r = c[:, k:, k:] - c[:, k:, :k] @ np.linalg.solve(
            c[:, :k, :k] + eye, c[:, :k, k:]
        )
        result.append((r.swapaxes(1, 2).conj() - r) / (2j * np.pi))
    return np.concatenate(result)


def fraction_limits(x, spectrum, full):
    """Range of area fractions for any coherent source or incoherent mixture.

    Use the supplied sampled window and trapezoid rule. The full-axis
    Gram matrix must be positive definite on the chosen source columns.
    This is a bound for this quadrature, not a confidence interval or
    a constraint on amplitudes outside this subspace.
    """
    x, s, g = map(np.asarray, (x, spectrum, full))
    if (
        x.ndim != 1
        or np.iscomplexobj(x)
        or len(x) < 2
        or not np.all(np.diff(x) > 0)
        or g.ndim != 2
        or not len(g)
        or g.shape[0] != g.shape[1]
        or s.shape != (len(x), *g.shape)
        or any(not np.isfinite(z).all() for z in (x, s, g))
        or any(
            not np.allclose(z, z.conj().swapaxes(-2, -1), rtol=1e-11, atol=1e-12)
            for z in (g, s)
        )
    ):
        raise ValueError("invalid energy window or source metric")
    if np.linalg.eigvalsh(g)[0] <= 0 or np.linalg.eigvalsh(
        s
    ).min() < -1e-10 * np.linalg.norm(g, 2):
        raise ValueError("singular source metric or non-passive spectral response")
    return eigvalsh(trapezoid(s, x, axis=0), g)[[0, -1]]
