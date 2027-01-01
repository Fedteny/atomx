"""Singlet TDHF response for the differential Ce:YAG attachment benchmark.

Use the same occupied and virtual DF-RHF spaces and Coulomb metric as
ce_response. Exchange enters the particle-hole irreducible kernel. The
attachment self-energy still uses static COHSEX, without a vertex on
the external electron line. The induced dipoles contribute to the charge
response only. Their reference field is already in the HF orbital gaps.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, cholesky

from docs.branch_physics import ce_response


def _budget(nph, naux, nao, nactive):
    """Conservative dense-array workspace estimate, excluding the HF object."""
    size = 8 * (
        6 * nph**2
        + 6 * nph * naux
        + 4 * naux**2
        + 2 * naux * nao**2
        + 4 * naux * nactive * (nao + nactive)
        + 256 * nao**2
    )
    if size > 4 * 1024**3:
        raise MemoryError("dense TDHF workspace exceeds 4 GiB")
    return size


def _pairs(mf, active, bath):
    active = np.asarray(active)
    occ, vir, gaps = ce_response._spaces(mf, active)
    if sum(gaps.shape) != mf.mol.nao:
        raise ValueError("complete molecular orbital space required")
    naux = mf.with_df.get_naoaux()
    nfield = naux + (len(bath) if bath is not None else 0)
    size = _budget(gaps.size, nfield, len(active), active.shape[1])
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active, bath)
    return occ, vir, gaps, ph, source, size


def _exchange(df, occ, vir):
    """(ij|ab) in ia,jb order from bare Coulomb factors only."""
    from pyscf import lib

    no, nv = occ.shape[1], vir.shape[1]
    naux = df.get_naoaux()
    oo = np.empty((naux, no * no))
    vv = np.empty((naux, nv * nv))
    start = 0
    for block in df.loop(blksize=64):
        ao = lib.unpack_tril(block)
        stop = start + len(ao)
        oo[start:stop] = (occ.T @ ao @ occ).reshape(len(ao), -1)
        vv[start:stop] = (vir.T @ ao @ vir).reshape(len(ao), -1)
        start = stop
    if start != naux:
        raise ValueError("incomplete DF exchange factors")
    return (oo.T @ vv).reshape(no, no, nv, nv).transpose(0, 2, 1, 3)


def _blocks(df, occ, vir, gaps, ph, *, include_minus, exchange=True):
    """Input ph is the unscaled ia field from ce_response._pairs."""
    no, nv = gaps.shape
    naux = df.get_naoaux()
    # Reshape the same Coulomb Gram matrix to obtain the crossed integral.
    direct = ph[:naux].T @ ph[:naux]
    plus = 4 * direct
    if len(ph) > naux:
        plus -= 4 * (ph[naux:].T @ ph[naux:])
    minus = np.zeros_like(plus) if include_minus else None
    if exchange:
        crossed = direct.reshape(no, nv, no, nv).transpose(0, 3, 2, 1)
        kernel = _exchange(df, occ, vir)
        p = plus.reshape(no, nv, no, nv)
        p -= kernel
        p -= crossed
        if include_minus:
            np.subtract(crossed, kernel, out=minus.reshape(no, nv, no, nv))
    plus.flat[:: len(plus) + 1] += gaps.ravel()
    if include_minus:
        minus.flat[:: len(minus) + 1] += gaps.ravel()
    return plus, minus


def blocks(mf, active, *, bath=None):
    """Full real singlet A+B and A-B in Ha, flattened (i,a) with a fast.

    For J=(ia|jb), K=(ij|ab), L=(ib|ja) and bare gap D,
    A+B=D+4(J-F.T F)-K-L and A-B=D-K+L. F is the packed
    outer dipole field transformed to occupied-virtual pairs.
    """
    occ, vir, gaps, ph, _, _ = _pairs(mf, active, bath)
    return _blocks(mf.with_df, occ, vir, gaps, ph, include_minus=True)


def _factor(matrix):
    try:
        return cholesky(matrix, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("unstable singlet TDHF Hessian") from exc


def _solve(plus, factor, ph, source, naux, no):
    """Reaction in the signed auxiliary metric using the full ia Hessian."""
    # M=diag(I,-I). With B=(B_Coulomb,F), W-v equals the outer
    # reaction -F.T F minus 4 times B.T M ph (A+B)^-1 ph.T M B.
    signed = ph.copy()
    signed[naux:] *= -1
    x = cho_solve((factor, True), signed.T, check_finite=False)
    residual = np.linalg.norm(plus @ x - signed.T) / max(1.0, np.linalg.norm(signed))
    if not residual < 1e-10:
        raise ArithmeticError("TDHF response residual too large")
    reaction = -4 * (signed @ x)
    reaction.flat[naux * (len(ph) + 1) :: len(ph) + 1] -= 1
    if not np.allclose(reaction, reaction.T, atol=1e-10, rtol=0):
        raise ArithmeticError("nonreciprocal TDHF response")
    reaction = (reaction + reaction.T) * 0.5
    pair = source[:, :, source.shape[1] :]
    field = (reaction @ pair.reshape(len(ph), -1)).reshape(pair.shape)
    coh = 0.5 * np.einsum("pab,pcb->ac", pair, field)
    sex = -np.einsum("pab,pcb->ac", pair[:, :, :no], field[:, :, :no])
    return coh, sex, float(residual)


def terms(mf, active, *, bath=None, onset=False):
    """Return the full static Coulomb hole, change of exchange (Ha), and checks.

    Use one spin for the intermediate electron. The singlet susceptibility
    includes both spins and both time orders. Subtract the corresponding
    gas terms before adding the correction to the atomic reference.
    """
    t0 = perf_counter()
    occ, vir, gaps, ph, source, size = _pairs(mf, active, bath)
    plus, minus = _blocks(mf.with_df, occ, vir, gaps, ph, include_minus=onset)
    t1 = perf_counter()
    factor = _factor(plus)
    naux = mf.with_df.get_naoaux()
    coh, sex, residual = _solve(plus, factor, ph, source, naux, occ.shape[1])
    t2 = perf_counter()
    report = dict(
        n_ph=gaps.size,
        n_aux=naux,
        n_bath=len(ph) - naux,
        estimated_workspace_bytes=size,
        scaled_residual=residual,
        build_s=t1 - t0,
        solve_s=t2 - t1,
    )
    if onset:
        report["onset"] = _onset(mf, active, occ, vir, plus, minus, factor)
    report["wall_s"] = perf_counter() - t0
    return coh, sex, report


def _lowest(plus, minus, factor):
    """Lowest isolated singlet from the inverse squared-frequency operator."""
    from scipy.linalg import solve_triangular
    from scipy.sparse.linalg import LinearOperator, eigsh

    # M=A-B=L L.T; the Hermitian squared problem has operator L.T (A+B) L.
    # Solve for its largest inverse eigenvalues and test both original equations.
    l = _factor(minus)

    def inverse(z):
        y = solve_triangular(l, z, lower=True, trans="T", check_finite=False)
        x = cho_solve((factor, True), y, check_finite=False)
        return solve_triangular(l, x, lower=True, check_finite=False)

    if len(plus) <= 64:
        w2, modes = np.linalg.eigh(l.T @ plus @ l)
    else:
        op = LinearOperator(plus.shape, matvec=inverse, dtype=np.float64)
        start = np.random.default_rng(816).normal(size=len(plus))
        scales, vec = eigsh(op, k=2, which="LA", v0=start, tol=1e-11, maxiter=500)
        w2, modes = 1 / scales[::-1], vec[:, ::-1]
    if not w2[0] > 0:
        raise ArithmeticError("nonpositive TDHF frequency")
    e = np.sqrt(w2[0])
    if len(w2) > 1 and np.sqrt(w2[1]) - e < 1e-8:
        raise ValueError("onset must be an isolated singlet")
    z = modes[:, 0]
    x = l @ z / np.sqrt(e)
    y = solve_triangular(l, z, lower=True, trans="T") * np.sqrt(e)
    residual = max(np.linalg.norm(plus @ x - e * y), np.linalg.norm(minus @ y - e * x))
    if not (residual < 1e-8 and abs(x @ y - 1) < 1e-10):
        raise ArithmeticError("TDHF onset residual check failed")
    return e, x, float(residual)


def _onset(mf, active, occ, vir, plus, minus, factor):
    """Bare length E1 of a closed-core singlet and its O-to-active character.

    The oxygen projector uses all O AOs in the symmetrically orthogonalized
    basis. The weight measures the normalized X+Y transition density. No
    state is selected by its strength or charge-transfer character. This
    is an excitation of the pre-attachment system. The external dipole omits
    local fields and induced bath dipoles.
    """
    t0 = perf_counter()
    e, x, residual = _lowest(plus, minus, factor)
    v = x.reshape(occ.shape[1], vir.shape[1])
    position = mf.mol.intor_symmetric("int1e_r", comp=3)
    mu = np.sqrt(2) * np.einsum("xia,ia->x", occ.T @ position @ vir, v)
    s = mf.get_ovlp()
    weights, u = np.linalg.eigh(s)
    if weights[0] <= 0:
        raise ValueError("positive AO metric required")
    root = (u * np.sqrt(weights)) @ u.T
    oxygen = np.zeros(len(occ), dtype=bool)
    for i, (_, _, lo, hi) in enumerate(mf.mol.aoslice_by_atom()):
        if mf.mol.atom_pure_symbol(i) == "O":
            oxygen[lo:hi] = True
    projection = root[oxygen] @ occ @ v @ (vir.T @ s @ active)
    return dict(
        energy_Ha=float(e),
        oscillator_strength=float(2 * e * (mu @ mu) / 3),
        oxygen_to_active=float(np.linalg.norm(projection) ** 2 / (x @ x)),
        residual_Ha=residual,
        wall_s=perf_counter() - t0,
    )
