"""All-mode direct RPA / one-shot G0W0 control for the Ce:YAG fragment.

Small real DF-RHF systems only. The mode expansion includes both time
orders of W-v. No exchange vertex, self-consistent Dyson solution, outer
electronic bath, plasmon pole approximation or fitted broadening.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk

from docs.branch_physics import ce_response


def _budget(nph, naux, nao, n):
    """Bound the dense mode solve and estimate peak float64 array storage."""
    # Includes copies and divide-and-conquer workspace, packed pair transforms,
    # pole contractions and the auxiliary static cross-check. Existing PySCF
    # objects, interpreter/BLAS overhead and the rest of the run are separate.
    size = 8 * (
        6 * nph**2
        + 6 * nph * naux
        + 4 * nph * n * nao
        + 12 * naux**2
        + 3 * naux * n * (nao + n)
        + 192 * nao**2
    )
    if nph > 4300 or size > 2 * 1024**3:
        raise MemoryError("dense direct RPA exceeds pair or workspace budget")
    return size


def _modes(ph, gap):
    """Squared frequencies are eigenvalues of D² + 4 BᵀB, B=P sqrt(D).

    P contains real metric-whitened particle-hole densities. The factor
    four includes both spins and both poles of the independent response.
    """
    ph *= np.sqrt(gap)
    h = dsyrk(4.0, ph, trans=1)
    h.flat[:: len(gap) + 1] += gap**2
    sq, q = eigh(h, lower=False, driver="evd", overwrite_a=True)
    if not np.isfinite(sq).all() or sq[0] <= 0:
        raise ArithmeticError("nonpositive direct RPA frequency")
    coupling = ph @ q
    worst = 0.0
    for i in range(0, len(q), 128):
        span = slice(i, i + 128)
        diff = ph.T @ coupling[:, span]
        diff *= 4
        diff += (gap[:, None] ** 2 - sq[span]) * q[:, span]
        error = np.linalg.norm(diff, axis=0) / sq[span]
        if not np.all(error <= 1e-9):
            raise ArithmeticError("direct RPA mode residual failed")
        worst = max(worst, float(error.max()))
    omega = np.sqrt(sq)
    coupling *= np.sqrt(2 / omega)
    return omega, coupling, worst


def onshell(mf, active):
    """Return a Hermitian on-shell correlation matrix in Ha and diagnostics.

    Require a complete invariant virtual subspace of the scalar reference.
    In its canonical frame take 1/2 [Σ_ac(ε_a) + Σ_ac(ε_c)]. Transform back
    before taking the embedded minus gas difference. Bare exchange belongs
    in the matched HF difference. Do not add a static COHSEX term as well.
    """
    t0 = perf_counter()
    active = np.asarray(active)
    occupied, virtual, gaps = ce_response._spaces(mf, active)
    n = active.shape[1]
    budget = _budget(gaps.size, mf.with_df.get_naoaux(), len(active), n)
    # _pairs returns its closure in occupied, virtual order after active.
    eps_o = mf.mo_energy[mf.mo_occ == 2]
    eps_v = mf.mo_energy[mf.mo_occ == 0]
    t = virtual.T @ mf.get_ovlp() @ active
    energy, rot = np.linalg.eigh(t.T @ (eps_v[:, None] * t))
    residual = float(np.linalg.norm((eps_v[:, None] - energy) * (t @ rot)))
    if not residual < 1e-6:
        raise ValueError("on-shell active space must be invariant under the HF field")
    ph, source = ce_response._pairs(mf.with_df, occupied, virtual, active @ rot)
    omega, coupling, error = _modes(ph, gaps.ravel())
    margin = min(energy[0] - eps_o.max(), eps_v.min() - energy[-1]) + omega[0]
    if not margin > 0:
        raise ValueError("on-shell interval crosses a G0W0 pole")
    eps = np.r_[eps_o, eps_v]
    sign = np.ones(len(eps))
    sign[len(eps_o) :] = -1
    # J_abm = sum_P (ab|P) R_Pm, for the full set b of intermediate states.
    pair = source[:, :, n:].reshape(len(ph), -1)
    vertex = (pair.T @ coupling).reshape(n, len(eps), len(omega))
    shift = sign[:, None] * omega
    flat = vertex.reshape(n, -1)
    static = (vertex / shift).reshape(n, -1) @ flat.T
    _, coh, sex, _ = ce_response.terms(mf, active)
    static_error = float(np.max(abs(rot @ static @ rot.T - coh - sex)))
    if not static_error < 1e-10:
        raise ArithmeticError("mode sum failed the independent static COHSEX check")
    denominator = (energy[:, None] - eps)[:, :, None] + shift
    sigma = (vertex / denominator).reshape(n, -1) @ flat.T
    if not np.isfinite(sigma).all():
        raise ArithmeticError("nonfinite on-shell correlation matrix")
    matrix = rot @ ((sigma + sigma.T) * 0.5) @ rot.T
    return matrix, dict(
        model="all direct RPA modes, Hermitian on-shell G0W0 correlation",
        n_ph=gaps.size,
        estimated_workspace_bytes=budget,
        active_residual_Ha=residual,
        max_relative_mode_residual=error,
        min_frequency_Ha=float(omega[0]),
        pole_margin_Ha=float(margin),
        static_error_Ha=static_error,
        wall_s=perf_counter() - t0,
    )
