"""Projected Dyson update of a retarded host, with channel loss accounting."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ProjectedResponse(NamedTuple):
    """Source-space matrices, energy first, no factor of 1/pi."""

    response: NDArray[np.complex128]
    host_loss: NDArray[np.complex128]
    kernel_loss: NDArray[np.complex128]


def _adj(x):
    return x.conj().swapaxes(-1, -2)


def _loss(x):
    return (_adj(x) - x) / (2j)


def _passive(loss, name, *, before=None):
    # Scale each channel separately. Mixing optical and scattering columns
    # makes a single tolerance relative to the largest source unreliable.
    # When the old loss is exhausted, roundoff is set by the terms
    # before subtraction, not by their nearly vanishing difference.
    reference = loss if before is None else before
    diag = reference.diagonal(axis1=1, axis2=2).real
    if not np.isfinite(loss).all() or np.any(diag < 0):
        raise ValueError(f"{name}: negative or nonfinite loss")
    scale = np.sqrt(np.maximum(diag, np.finfo(float).tiny))
    normalized = loss / scale[:, :, None] / scale[:, None, :]
    # Check all directions at the same roundoff scale, including those
    # with nonzero loss only in a coherent combination of channels.
    tolerance = 32 * loss.shape[-1] * np.finfo(float).eps
    if not np.isfinite(normalized).all() or np.any(
        np.linalg.eigvalsh(normalized)[:, 0] < -tolerance
    ):
        raise ValueError(f"{name}: non-passive loss")


def projected_dyson(
    green: ArrayLike, kernel: ArrayLike, *, n_sources: int, removed: ArrayLike = 0.0
) -> ProjectedResponse:
    """Replace a known scattering-channel loss, solving once for all sources.

    For each energy take B=[D,F] in one orthonormal carrier. D contains
    n_sources arbitrary, possibly dependent columns and F contains p
    orthonormal channels. Supply green=B† G0 B with shape (ne, n, n),
    n=n_sources+p. Keep both directed retarded legs; they need not be
    adjoints. Supply the new retarded self-energy kernel as (p,p) or
    (ne,p,p), and removed as a nonnegative scalar or (ne,) halfwidth
    **already present** as -i removed F F† in the host Hamiltonian.
    Use a common energy unit and its inverse for G0. With removed=0
    nothing is subtracted. Block energies at the caller to bound memory.

    Returns D† G D and the residual host and new kernel contributions to
    (D† G† D - D† G D)/(2i). No optical normalization or convolution.
    Solves only p-dimensional systems; kernel may have deficient rank.
    Rejects a smallest singular value at or below 1e-10 times the
    larger of unity and the system norm, including scalar cancellation.
    The caller must match the metric, energy reference and channel identity.
    Pointwise passivity cannot certify that attribution, frequency-domain
    causality, or convergence of a supplied continuum.
    """
    g = np.asarray(green, dtype=np.complex128)
    k = np.asarray(kernel, dtype=np.complex128)
    width = np.asarray(removed)
    if g.ndim != 3 or not g.size or g.shape[1] != g.shape[2]:
        raise ValueError("expected one nonempty square projection per energy")
    ne, n, _ = g.shape
    if (
        isinstance(n_sources, bool)
        or not isinstance(n_sources, (int, np.integer))
        or not 0 < n_sources < n
    ):
        raise ValueError("need both source and scattering columns")
    d = int(n_sources)
    p = n - d
    if k.shape not in ((p, p), (ne, p, p)):
        raise ValueError("kernel shape does not match channels")
    if (
        width.shape not in ((), (ne,))
        or width.dtype.kind not in "fiu"
        or not np.isfinite(width).all()
        or np.any(width < 0)
    ):
        raise ValueError("invalid removed halfwidth")
    if not np.isfinite(g).all() or not np.isfinite(k).all():
        raise ValueError("nonfinite projection or kernel")
    gamma = np.broadcast_to(width, (ne,))[:, None, None]
    k = np.broadcast_to(k, (ne, p, p))
    fg = g[:, d:, :]
    # Optical theorem in the joint source/channel space, before dressing.
    original = _loss(g)
    budget = original - gamma * (_adj(fg) @ fg)
    _passive(budget, "host", before=original)
    _passive(_loss(k), "kernel")
    delta = k + 1j * gamma * np.eye(p)
    a = np.eye(p) - fg[:, :, d:] @ delta
    # cond alone is one for a scalar even if subtraction erased every
    # significant digit. Measure the inverse gain against I as well.
    sv = np.linalg.svd(a, compute_uv=False)
    if not np.all(sv[:, -1] > np.maximum(1.0, sv[:, 0]) / 1e10):
        raise ArithmeticError("singular or ill-conditioned projected system")
    x = np.linalg.solve(a, fg[:, :, :d])
    # Effective source in B coordinates: [I; delta F† G D].
    source = np.concatenate((np.broadcast_to(np.eye(d), (ne, d, d)), delta @ x), axis=1)
    if not np.allclose(fg @ source, x, rtol=1e-10, atol=1e-13):
        raise ArithmeticError("projected Dyson residual")
    response = g[:, :d, :] @ source
    host = _adj(source) @ budget @ source
    bath = _adj(x) @ _loss(k) @ x
    loss = _loss(response)
    if not np.isfinite(response).all() or not np.allclose(
        host + bath, loss, rtol=1e-10, atol=1e-13
    ):
        raise ArithmeticError("optical theorem residual")
    # A debit within rounding error before the solve can become a
    # significant gain near a resonance. Closure alone cannot detect it:
    # positive kernel loss can conceal a negative host contribution.
    # Use the larger bare/dressed source loss per channel, not the
    # potentially amplified debit, to set the roundoff scale.
    scale = np.maximum(original[:, :d, :d].real, loss.real)
    _passive(host, "dressed host", before=scale)
    _passive(bath, "dressed kernel", before=scale)
    _passive(loss, "response", before=scale)
    return ProjectedResponse(response, host, bath)
