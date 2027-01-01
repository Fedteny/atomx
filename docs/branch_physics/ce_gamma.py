"""Exchange at both ends of the Ce attachment calculation.

Real closed-shell analogue of Maggio and Kresse, arXiv:1706.01815,
Eqs. 17–25. The optional dynamic dipole exterior enters the charge
kernel only. All matrices use Ha and the same transported active space.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from docs.branch_physics import ce_modes, ce_response, ce_tdhf


def _vertices(df, occ, vir, source, ph):
    """Direct, (pi|ba) and (pa|bi) vertices in p,b,i,a order."""
    from pyscf import lib

    no, nv = occ.shape[1], vir.shape[1]
    mo = np.column_stack((occ, vir))
    naux, n, nmo = source.shape
    f = np.empty((naux, nmo, nmo))
    i = 0
    for block in df.loop(blksize=64):
        f[i : i + len(block)] = mo.T @ lib.unpack_tril(block) @ mo
        i += len(block)
    if i != naux:
        raise ValueError("incomplete two-electron transformation")
    direct = source.reshape(naux, -1).T @ ph
    ka = source[:, :, :no].reshape(naux, -1).T @ f[:, :, no:].reshape(naux, -1)
    kb = source[:, :, no:].reshape(naux, -1).T @ f[:, :, :no].reshape(naux, -1)
    return (
        direct.reshape(n, nmo, no * nv),
        ka.reshape(n, no, nmo, nv).transpose(0, 2, 1, 3).reshape(n, nmo, -1),
        kb.reshape(n, nv, nmo, no).transpose(0, 2, 3, 1).reshape(n, nmo, -1),
    )


def _check(mat, left, right):
    # Check the couplings outside every symmetry-allowed sector before
    # changing the algorithm. No threshold is used to select matrix elements.
    error = 0.0
    for s in np.unique(left):
        a = mat[np.ix_(left == s, right != s)]
        error = max(error, float(np.linalg.norm(a)))
    if not error < 1e-9:
        raise ArithmeticError(f"broken D2 selection rule ({error})")
    return error


def _active(mf, active, vir, eps):
    t = vir.T @ mf.get_ovlp() @ active
    e, rot = np.linalg.eigh(t.T @ (eps[:, None] * t))
    projection = t @ rot
    err = np.linalg.norm((eps[:, None] - e) * projection)
    if not err < 1e-6:
        raise ValueError("expected an invariant virtual space")
    return e, rot, projection, float(err)


def _sector_poles(p, q, mu, w, energy, occ, j, ka, kb, ext):
    """Return the direct leg and the signed exchange leg.

    For a particle intermediate the exchange partner of (pb|ia) at
    forward time is (pa|bi). For a hole it is (pi|ba). Backward modes
    interchange them. The outer mode never exchanges electrons.
    """
    n = len(j)
    shape = n, -1, len(w)
    left = np.sqrt(2.0) * (j.reshape(n * len(energy), -1) @ p)
    if mu.size:
        left -= ext.reshape(n * len(energy), -1) @ mu / np.sqrt(2.0)
    sign = np.where(occ, 1.0, -1.0)
    forward = (ka + kb).reshape(n * len(energy), -1) @ p
    backward = (ka - kb).reshape(n * len(energy), -1) @ q
    ex = -(forward.reshape(shape) + sign[None, :, None] * backward.reshape(shape)) / (
        2 * np.sqrt(2.0)
    )
    poles = energy[:, None] - sign[:, None] * w
    return poles.ravel(), left.reshape(n, -1), ex.reshape(n, -1)


def _evaluate(e, poles, left, right):
    """Hermitize the two legs and the on-shell energy arguments separately."""
    if not np.isfinite(poles).all():
        raise ArithmeticError("invalid pole energies")
    den = e[:, None] - poles
    if np.any(den == 0):
        raise ArithmeticError("on-shell pole")
    a = (left / den) @ right.T
    if left is not right:
        a = (a + (right / den) @ left.T) * 0.5
    return (a + a.T) * 0.5


def terms(
    mf, active, *, bath=None, radius=None, split=False, exchange=True, dyson=False
):
    """Return on-shell test-charge, vertex increment, zero-frequency
    test-charge correction and diagnostics. Never add a second bare SOX.
    """
    t0 = perf_counter()
    active = np.asarray(active)
    nao = mf.mol.nao
    if (
        mf.mo_coeff.shape != (nao, nao)
        or mf.mo_occ.shape != (nao,)
        or mf.mo_energy.shape != (nao,)
    ):
        raise ValueError("complete molecular orbital space required")
    canonical_error = 0.0
    if split:
        ce_response._spaces(mf, active)  # Check the supplied orbitals before rotating.
        mf, labels, canonical_error = ce_modes.canonical(mf)
    occ, vir, gaps = ce_response._spaces(mf, active)
    no, nv = gaps.shape
    n = active.shape[1]
    nf = 0 if bath is None else len(bath)
    na = mf.with_df.get_naoaux()
    if gaps.size > 6500 or nf > 480 or n > 12 or (not split and gaps.size + nf > 4800):
        raise MemoryError("dense response or mode budget exceeded")
    estimate = ce_tdhf._budget(gaps.size, na + nf, len(active), n)
    # Additional dense mode arrays, transformed vertices and pole tables.
    size = estimate + 8 * (4 * n * nao * (gaps.size + nf) + 6 * (gaps.size + nf) ** 2)
    if size > 6 * 1024**3:
        raise MemoryError("coupled mode budget exceeds 6 GiB")
    eo, ev = mf.mo_energy[mf.mo_occ == 2], mf.mo_energy[mf.mo_occ == 0]
    eps = np.r_[eo, ev]
    e, rotation, t, err = _active(mf, active, vir, ev)
    # Canonicalize only the active external legs; keep every inner line.
    stiffness, field, il, freq = ce_modes.exterior(mf, bath, radius, split)
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active @ rotation, field)
    plus, minus = ce_tdhf._blocks(
        mf.with_df, occ, vir, gaps, ph[:na], include_minus=True, exchange=exchange
    )
    charge = ph[na:]
    pair = source[:, :, n:]
    direct, ka, kb = _vertices(mf.with_df, occ, vir, pair[:na], ph[:na])
    if not exchange:
        ka.fill(0)
        kb.fill(0)
    ext = pair[na:].transpose(1, 2, 0)
    if split:
        ml = np.r_[labels[mf.mo_occ == 2], labels[mf.mo_occ == 0]]
        al = ml[no:][np.argmax(abs(t), axis=0)]
        _check(t, ml[no:], al)
    else:
        ml = np.zeros(len(eps), int)
        al = np.zeros(n, int)
    pl = (ml[:no, None] ^ ml[no:]).ravel()
    rows = (al[:, None] ^ ml).ravel()
    leakage = max(
        _check(plus, pl, pl),
        _check(minus, pl, pl),
        _check(charge, il, pl),
        _check(stiffness, il, il),
        _check(pair[na:].reshape(nf, n * len(eps)), il, rows),
        *(_check(x.reshape(n * len(eps), -1), rows, pl) for x in (direct, ka, kb)),
    )
    start = perf_counter()
    results = np.zeros((3, n, n))
    lowest = np.inf
    residual = 0.0
    sizes = []
    pieces = {block: [] for block in np.unique(al)}
    if dyson and not split and len(eps) * (gaps.size + nf) * n > 2_000_000:
        raise MemoryError("use symmetry sectors for the full Dyson matrix")
    for ir in np.unique(np.r_[pl, il]):
        h = np.flatnonzero(pl == ir)
        b = np.flatnonzero(il == ir)
        sizes.append(len(h) + len(b))
        w, p, q, mu, r = ce_modes.solve(
            plus[np.ix_(h, h)],
            minus[np.ix_(h, h)],
            charge[np.ix_(b, h)],
            stiffness[np.ix_(b, b)],
        )
        margin = min(e.min() - eo.max(), ev.min() - e.max()) + w.min()
        if not margin > 0:
            raise ArithmeticError("on-shell interval reaches a pole")
        lowest = min(lowest, float(w.min()))
        residual = max(residual, r)
        for block in np.unique(al):
            i = np.flatnonzero(al == block)
            k = np.flatnonzero(ml == (ir ^ block))
            if not len(k):
                continue
            ix = np.ix_(i, k, h)
            poles, left, ex = _sector_poles(
                p,
                q,
                mu,
                w,
                eps[k],
                k < no,
                direct[ix],
                ka[ix],
                kb[ix],
                ext[np.ix_(i, k, b)],
            )
            if dyson:
                pieces[block].append((poles, left, left + ex))
            dest = np.ix_(i, i)
            results[0][dest] += _evaluate(e[i], poles, left, left)
            results[1][dest] += _evaluate(e[i], poles, left, ex)
            static = (np.where(k < no, 1.0, -1.0)[:, None] / w).ravel()
            results[2][dest] += (left * static) @ left.T
    if sum(sizes) != gaps.size + nf or not np.isfinite(results).all():
        raise ArithmeticError("incomplete mode resolution")
    extras = {}
    if dyson:
        from docs.branch_physics import ce_roots

        start_roots = perf_counter()
        blocks = []
        correction = np.zeros((n, n))
        for block, entries in pieces.items():
            i = np.flatnonzero(al == block)
            correction[np.ix_(i, i)], report = ce_roots.effective(
                e[i], entries, eo.max() - lowest, ev.min() + lowest
            )
            blocks.append(report)
            entries.clear()
        extras = dict(
            dyson_Ha=(rotation @ correction @ rotation.T).tolist(),
            dyson=blocks,
            roots_s=perf_counter() - start_roots,
        )
    return (
        *(rotation @ results @ rotation.T),
        dict(
            **extras,
            estimated_workspace_bytes=size,
            n_ph=gaps.size,
            n_dipole=nf,
            irrep_sizes=sizes,
            canonical_residual=canonical_error,
            active_residual_Ha=err,
            max_offblock_norm=leakage,
            mode_residual=residual,
            lowest_Ha=lowest,
            pole_margin_Ha=lowest + min(e.min() - eo.max(), ev.min() - e.max()),
            local_bath_frequency_Ha=freq,
            build_s=start - t0,
            wall_s=perf_counter() - t0,
        ),
    )
