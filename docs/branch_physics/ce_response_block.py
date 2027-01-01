"""Low singlet blocks in the A+B metric, with a count independent of the trials."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import eigh, qr
from scipy.linalg.lapack import dpotrf, dpotri, dsytrf

from docs.branch_physics import ce_bright, ce_response


def inertia(plus, minus, frequency):
    """Count roots below a gap without multiplying the two response matrices.

    For M=A-B positive and P=A+B, the pencil P - w² M^{-1} is congruent
    to M^{1/2} P M^{1/2} - w² I. Inspect all 1x1 and 2x2 pivot blocks.
    """
    inv, i = dpotrf(minus, lower=1, clean=0)
    if i:
        raise ArithmeticError("unstable A-B")
    inv, i = dpotri(inv, lower=1, overwrite_c=1)
    if i:
        raise ArithmeticError("singular A-B")
    inv *= -(frequency**2)
    inv += plus
    ld, piv, i = dsytrf(inv, lower=1, lwork=64 * len(inv), overwrite_a=1)
    if i:
        raise ArithmeticError("ambiguous inertia at boundary")
    i = neg = 0
    while i < len(ld):
        if piv[i] > 0:
            neg += int(ld[i, i] < 0)
            i += 1
        else:
            if i + 1 >= len(ld) or piv[i + 1] != piv[i]:
                raise ArithmeticError("invalid two-row pivot")
            neg += int(np.sum(np.linalg.eigvalsh(ld[i : i + 2, i : i + 2]) < 0))
            i += 2
    return neg


def _directions(x, basis):
    # Orthogonalize the search directions only. Every physical ndof survives.
    for _ in range(2):
        x = x - basis @ (basis.T @ x)
    q, r, _ = qr(x, mode="economic", pivoting=True, check_finite=False)
    d = np.abs(r.diagonal())
    return q[:, : np.count_nonzero(d > np.finfo(float).eps * max(x.shape) * d.max())]


def modes(plus, minus, nroots, *, verbose=False):
    """Solve both TDHF equations. No approximate roots accepted on iteration failure."""
    n = len(plus)
    if not (
        plus.shape == minus.shape == (n, n)
        and type(nroots) is int
        and 0 < nroots <= n
        and np.isrealobj(plus)
        and np.isrealobj(minus)
    ):
        raise ValueError("expected matching real response operators")
    t = perf_counter()
    need = min(n, nroots + 16)
    diag = plus.diagonal() * minus.diagonal()
    if not (
        np.isfinite(diag).all()
        and np.min(plus.diagonal()) > 0
        and np.min(minus.diagonal()) > 0
    ):
        raise ArithmeticError("invalid TDHF diagonal")
    limit = min(n, 2400)
    start = min(n, 2 * need)
    if start > limit or n > 14500:
        raise MemoryError("response block exceeds benchmark budget")
    for a in (plus, minus):
        for k in range(0, n, 128):
            if (
                not np.allclose(a[k : k + 128], a.T[k : k + 128], atol=1e-10, rtol=0)
                or not np.isfinite(a[k : k + 128]).all()
            ):
                raise ValueError("nonfinite or asymmetric response")
    sub = np.zeros((n, start))
    sub[np.argsort(diag)[:start], np.arange(start)] = 1
    v = u = w = np.empty((n, 0))
    hist = []
    for _ in range(48):
        if sub.shape[1] == 0 or v.shape[1] + sub.shape[1] > limit:
            raise ArithmeticError("exhausted trial space")
        fresh = plus @ sub
        v = np.column_stack((v, sub))
        u = np.column_stack((u, fresh))
        w = np.column_stack((w, minus @ fresh))
        sq, z = eigh(u.T @ w, u.T @ v, subset_by_index=(0, need - 1), check_finite=True)
        if sq[0] <= 0:
            raise ArithmeticError("unstable A+B")
        freq = np.sqrt(sq)
        count = ce_bright._count(freq, nroots, n)
        p = (v @ z) * np.sqrt(freq)
        q = (u @ z) / np.sqrt(freq)
        residual = w @ z / np.sqrt(freq) - p * freq
        err = np.linalg.norm(residual, axis=0)
        hist.append([v.shape[1], float(np.max(err[:count]))])
        if verbose:
            print(hist[-1], perf_counter() - t, flush=True)
        if max(err[:count]) < 1e-10 and (count == n or err[count] < 1e-9):
            break
        active = err > 1e-10
        # Diagonal preconditioner for the squared problem, free of shifts.
        sub = _directions(residual[:, active] / diag[:, None], v)
        if limit == n:
            sub = sub[:, : n - v.shape[1]]
    else:
        raise ArithmeticError("block iterations did not converge")
    t1 = perf_counter()
    cutoff = (freq[count - 1] + freq[count]) / 2 if count < n else freq[-1] * 2
    # A Ritz value can lie just above a multiplet yet be a spurious
    # "next root" when a missing direction is invisible to the trials.
    # Count through at least the whole closed degeneracy interval.
    if count < n:
        limit_ha = np.nextafter(freq[count - 1] + ce_bright._DEGENERACY_HA, np.inf)
        cutoff = max(cutoff, limit_ha)
    nlow = inertia(plus, minus, cutoff)
    if nlow != count:
        raise ArithmeticError("missing lower states")
    freq, p, q = freq[:count], p[:, :count], q[:, :count]
    err = max(
        np.linalg.norm(plus @ p - q * freq, axis=0).max(),
        np.linalg.norm(minus @ q - p * freq, axis=0).max(),
    )
    metric = np.max(abs(p.T @ q - np.eye(count)))
    if not (err < 1e-8 and metric < 1e-10):
        raise ArithmeticError("residual or normalization mismatch")
    return (
        freq,
        p,
        dict(
            residual_Ha=float(err),
            metric_error=float(metric),
            count=nlow,
            cutoff_Ha=float(cutoff),
            iterations=hist,
            subspace_s=t1 - t,
            inertia_and_residual_s=perf_counter() - t1,
        ),
    )


def blocks(df, occ, vir, gaps, ph, *, slab=6):
    """Hold at most one occupied-index slab of J, K and the crossed J."""
    from pyscf import lib

    no, nv = gaps.shape
    n = gaps.size
    m = df.get_naoaux()
    if not 1 <= slab <= no or ph.shape[1] != n or len(ph) < m:
        raise ValueError("invalid slab or particle-hole representation")
    if (
        n > 14500
        or 8 * (2 * n * n + 3 * slab * nv * n + m * (no * no + nv * nv)) > 11 * 1024**3
    ):
        raise MemoryError("blocked assembly exceeds workspace")
    oo = np.empty((m, no * no))
    vv = np.empty((m, nv * nv))
    start = 0
    for block in df.loop(blksize=32):
        z = lib.unpack_tril(block)
        stop = start + len(z)
        oo[start:stop] = (occ.T @ z @ occ).reshape(len(z), -1)
        vv[start:stop] = (vir.T @ z @ vir).reshape(len(z), -1)
        start = stop
    if start != m:
        raise ValueError("incomplete auxiliary factors")
    plus = np.empty((n, n))
    minus = np.empty_like(plus)
    for i in range(0, no, slab):
        j = min(i + slab, no)
        region = slice(i * nv, j * nv)
        shape = (j - i, nv, no, nv)
        direct = ph[:m, region].T @ ph[:m]
        crossed = direct.reshape(shape).transpose(0, 3, 2, 1)
        kernel = (
            (oo[:, i * no : j * no].T @ vv)
            .reshape(j - i, no, nv, nv)
            .transpose(0, 2, 1, 3)
        )
        np.subtract(crossed, kernel, out=minus[region].reshape(shape))
        part = plus[region]
        np.multiply(direct, 4, out=part)
        if len(ph) > m:
            part -= 4 * (ph[m:, region].T @ ph[m:])
        part.reshape(shape)[:] -= kernel
        part.reshape(shape)[:] -= crossed
        del part, kernel, crossed, direct
    for a in (plus, minus):
        a.flat[:: n + 1] += gaps.ravel()
    return plus, minus


def response(mf, active, bath, *, nroots=96):
    """Complete electronic pair basis. Bare length-gauge optical external field."""
    t = perf_counter()
    if bool(getattr(mf, "ce_fixed_bath", False)) != (bath is not None):
        raise ValueError("different stationary bath")
    occ, vir, gaps = ce_response._spaces(mf, active)
    n = gaps.size
    m = mf.with_df.get_naoaux() + (0 if bath is None else len(bath))
    if sum(gaps.shape) != mf.mol.nao or active.shape != (mf.mol.nao, 12):
        raise ValueError("require complete orbitals and the transported 4f+5d space")
    # Allow a larger, independently bounded peak than the old 4 GiB dense solver.
    size = 8 * (
        4 * n * n
        + 7 * n * min(n, 2400)
        + 3 * m * n
        + 2 * m * len(active) ** 2
        + 8 * min(n, 2400) ** 2
    )
    if size > 11 * 1024**3 or n > 14500:
        raise MemoryError("full-space response exceeds slab budget")
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active, bath)
    del source
    plus, minus = blocks(mf.with_df, occ, vir, gaps, ph, slab=min(6, len(occ.T)))
    t1 = perf_counter()
    print("blocks", n, t1 - t, flush=True)
    freq, p, check = modes(plus, minus, nroots)
    mu = (occ.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ vir).reshape(3, n)
    proj = ce_bright._projectors(mf, active, occ, vir)
    r = ce_bright._lines(freq, p, mu, proj, (4 / 3) * np.sum((mu @ minus) * mu))
    line = r["first_bright_ct"]
    if line is None or line["multiplicity"] != 1:
        raise ArithmeticError("no isolated CT transition")
    density = p[:, line["first_root"] - 1].reshape(gaps.shape).copy()
    line["decomposition_Ha"] = ce_bright._decompose(
        mf.with_df, occ, vir, gaps, ph, density, line["energy_Ha"]
    )
    r.update(
        check,
        n_ph=n,
        estimated_workspace_bytes=size,
        build_s=t1 - t,
        wall_s=perf_counter() - t,
    )
    return occ, vir, density, r
