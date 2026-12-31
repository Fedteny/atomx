"""Stream closed-shell V^N exchange by angular rank in a fixed radial basis."""

import numpy as np

from atomx.angular.coefficients import exchange_lambda
from atomx.methods.mbpt import _allowed_k_range
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.bspline.shell_exchange import direct_field


def fields(z, nuclear, shells, kappas, cache, *, stream=False):
    """Closed neutral configuration, including the nonlocal PP/QQ/QP blocks.

    Each entry of shells represents a full jj subshell. Inputs are real
    padded orbitals in the basis of cache. Only one monopole density is
    needed for all kappa. When streaming, release this grid's shared
    geometry after each rank (intended for isolated large calculations).
    """
    ws = cache.bsp_data
    n = ws["ns"]
    keys = tuple(kappas)
    if (
        not keys
        or not all(isinstance(k, int) and k for k in keys)
        or len(set(keys)) != len(keys)
        or not shells
        or any(not a.k for a in shells)
        or sum(2 * abs(a.k) for a in shells) != z
    ):
        raise ValueError("require neutral closed shells and unique kappas")
    p, q = (np.stack([getattr(a, x) for a in shells]) for x in ("p", "q"))
    if np.any(p[:, ws["nsp"] :]) or np.any(q[:, ws["nsq"] :]):
        raise ValueError("invalid radial padding")
    pp, qq = direct_field(p, q, np.array([2 * abs(a.k) for a in shells], float), cache)
    result = {}
    plan = {}
    for k in keys:
        h, s = build_dirac_matrices(n, k, z, ws, nuclear)
        h[:n, :n] += pp
        h[n:, n:] += qq
        result[k] = h, s
        for i, a in enumerate(shells):
            for rank in _allowed_k_range(k, a.k):
                w = -exchange_lambda(k, a.k, rank) / (2 * abs(k))
                if w:
                    plan.setdefault(rank, {}).setdefault(k, np.zeros(len(shells)))[
                        i
                    ] = w
    for rank, terms in sorted(plan.items()):
        for k, weights in terms.items():
            h = result[k][0]
            h[:n, :n] += cache.exchange_from_orbitals(rank, "pppp", p, p, weights)
            h[n:, n:] += cache.exchange_from_orbitals(rank, "qqqq", q, q, weights)
            qp = cache.exchange_from_orbitals(rank, "qpqp", q, p, weights)
            h[n:, :n] += qp
            h[:n, n:] += qp.T
        if stream:
            cache.release_shared_banks()
    return result
