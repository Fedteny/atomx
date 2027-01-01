"""Second-order attachment self-energy for the scalar Ce:YAG benchmark.

A real, closed-shell density-fitted HF reference defines all internal lines.
The optional outer dipoles stay at the HF stationary field. All vertices
use the bare electronic Coulomb interaction in that basis. No dynamical
bath, repeated screening, or self-consistent Dyson update is included.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from docs.branch_physics import ce_response


def _budget(no, nv, naux, nao, n):
    """Preflight storage in addition to the existing PySCF object."""
    # Allow for the packed-to-square AO batch, transformed pairs and a
    # full batch of amplitudes, denominators, exchanged and weighted arrays.
    pairs = naux * (no * nv + n * (no + nv + n))
    tile = max(_tile(no, nv, n) * no**2, _tile(nv, no, n) * nv**2)
    size = 8 * (256 * nao**2 + 3 * pairs + 5 * n * tile)
    if size > 2 * 1024**3:
        raise MemoryError("second-order attachment exceeds workspace budget")
    return size


def _tile(paired, single, n):
    # Keep both exchange-related lines in the same tile.
    return min(single, max(1, 2**21 // (n * paired**2)))


def _sector(energy, pair_e, single_e, source, ph):
    """One time order in the canonical active frame, before Hermitization.

    For 2p1h, a,b are virtual and i occupied. For 2h1p interchange these
    spaces. Store V[p,a,i,b] = (pa|ib), with chemists' ERI ordering.
    """
    n, m = len(energy), len(pair_e)
    direct = np.zeros((n, n))
    exchange = np.zeros_like(direct)
    step = _tile(m, len(single_e), n)
    left = source.reshape(len(ph), n * m).T
    for start in range(0, len(single_e), step):
        span = slice(start, start + step)
        right = ph[:, span, :].reshape(len(ph), -1)
        v = (left @ right).reshape(n, m, -1, m)
        pole = (pair_e[:, None, None] - single_e[None, span, None]) + pair_e
        weighted = energy[:, None, None, None] - pole
        np.divide(v, weighted, out=weighted)
        w = weighted.reshape(n, -1)
        direct += 2 * (w @ v.reshape(n, -1).T)
        exchange -= w @ v.swapaxes(1, 3).reshape(n, -1).T
    return direct, exchange


def terms(mf, active):
    """Return direct and signed exchange matrices (Ha) and diagnostics.

    The sum is the full 2p1h + 2h1p second-order correlation self-energy.
    Closed-shell spin summation gives 2 V[p,a,i,b] V[q,a,i,b] minus
    V[p,a,i,b] V[q,b,i,a] over epsilon_p + epsilon_i - epsilon_a - epsilon_b.
    As in ce_dynamic.onshell, symmetrize the two external energy evaluations
    in a canonical active frame before rotating back. The active frame must
    span an invariant virtual subspace. Do not add the direct term to GW,
    where it is already present. Bare HF exchange is separate.
    """
    t0 = perf_counter()
    active = np.asarray(active)
    occ, vir, gaps = ce_response._spaces(mf, active)
    no, nv = gaps.shape
    if no + nv != mf.mol.nao:
        raise ValueError("complete MO space required for second-order closure")
    n = active.shape[1]
    budget = _budget(no, nv, mf.with_df.get_naoaux(), len(active), n)
    eo = mf.mo_energy[mf.mo_occ == 2]
    ev = mf.mo_energy[mf.mo_occ == 0]
    t = vir.T @ mf.get_ovlp() @ active
    energy, rot = np.linalg.eigh(t.T @ (ev[:, None] * t))
    residual = float(np.linalg.norm((ev[:, None] - energy) * (t @ rot)))
    if not residual < 1e-6:
        raise ValueError("on-shell active space must be invariant under the HF field")
    margin = min(energy[0] - eo.max(), ev.min() - energy[-1]) + gaps.min()
    if not margin > 0:
        raise ValueError("on-shell interval reaches a second-order pole")
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active @ rot)
    ph = ph.reshape(len(ph), no, nv)
    pd, px = _sector(energy, ev, eo, source[:, :, n + no :], ph)
    hd, hx = _sector(energy, eo, ev, source[:, :, n : n + no], ph.swapaxes(1, 2))

    def lift(x):
        if not np.isfinite(x).all():
            raise ArithmeticError("nonfinite second-order self-energy")
        return rot @ ((x + x.T) * 0.5) @ rot.T

    direct, exchange = lift(pd + hd), lift(px + hx)
    return (
        direct,
        exchange,
        dict(
            model="bare second-order correlation, 2p1h and 2h1p, Hermitian on-shell",
            n_2p1h=no * nv**2,
            n_2h1p=nv * no**2,
            active_residual_Ha=residual,
            pole_margin_Ha=float(margin),
            estimated_workspace_bytes=budget,
            wall_s=perf_counter() - t0,
        ),
    )
