"""Constrained, state-specific core and ligand response for Ce:YAG.

Hold one attached electron in a Kramers doublet. Optimize a common,
time-reversal invariant core orthogonal to both members. The extra exclusion
of the empty partner and use of a fixed transported valence frame are model
restrictions. No bare interaction between members of the ensemble is allowed.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import block_diag, eigh, qr

from docs.branch_physics import ce_project, ce_response


def _kramers(a, b):
    """Time-reversal invariant matrix in alpha, beta block order."""
    return np.block([[a, b], [-b.conj(), a.conj()]])


def _transform(mol, source, mo, rows):
    """DF or whitened bath factors in the orthonormal molecular frame."""
    from pyscf import lib

    out = np.empty((rows, mo.shape[1], mo.shape[1]))
    i = 0
    for block in source:
        if block.shape[1] != mol.nao * (mol.nao + 1) // 2 or np.iscomplexobj(block):
            raise ValueError("expected real packed operators")
        out[i : i + len(block)] = (
            mo.T @ lib.unpack_tril(np.ascontiguousarray(block)) @ mo
        )
        i += len(block)
    if i != rows or not np.isfinite(out).all():
        raise ValueError("invalid auxiliary operators")
    return out


class _Frame:
    """One reference and all its spin-independent AO pair factors."""

    def __init__(self, mf, active, bath):
        o, v, _ = ce_response._spaces(mf, active)
        mo = np.column_stack((o, v))
        n = mo.shape[1]
        if n != mf.mol.nao:
            raise ValueError("complete molecular orbital space required")
        if v.shape[1] < 2:
            raise ValueError("expected a virtual doublet beyond the excluded pair")
        naux = mf.with_df.get_naoaux()
        if hasattr(mf, "ce_fixed_bath") != (bath is not None):
            raise ValueError("pass the bath of the optimized reference exactly once")
        if bath is not None and (bath.ndim != 2 or not len(bath)):
            raise ValueError("invalid bath")
        nfield = len(bath) if bath is not None else 0
        if 8 * n * n * (naux + nfield + 512) > 2**31:
            raise MemoryError("dense response factors exceed workspace budget")
        self.nocc = o.shape[1]
        self.active = mo.T @ mf.get_ovlp() @ active
        self.df = _transform(mf.mol, mf.with_df.loop(blksize=32), mo, naux)
        if bath is not None:
            chunks = (bath[i : i + 32] for i in range(0, len(bath), 32))
            self.bath = _transform(mf.mol, chunks, mo, nfield).reshape(nfield, -1)
        else:
            self.bath = np.empty((0, n * n))
        f = mo.T @ mf.get_fock() @ mo
        self.fock = block_diag(f, f)
        self.p0 = np.diag(np.tile(np.arange(n) < self.nocc, 2).astype(float))

    def field(self, d):
        """Bare spinor J-K and the *incremental* classical field of d."""
        n = self.df.shape[1]
        a, b = d[:n, :n], d[:n, n:]
        if not np.allclose(d, _kramers(a, b), atol=1e-10, rtol=0):
            raise ValueError("density violates time reversal")
        rho = 2 * a.real.ravel()
        pairs = self.df.reshape(len(self.df), -1)
        j = (pairs.T @ (pairs @ rho)).reshape(n, n)
        u = self.bath @ rho
        potential = -(self.bath.T @ u).reshape(n, n)
        # Four real spin blocks. Combine columns for both matrix products.
        x = np.hstack((a.real, a.imag, b.real, b.imag))
        k = np.zeros_like(x)
        for start in range(0, len(self.df), 64):
            factors = self.df[start : start + 64].reshape(-1, n)
            # For each symmetric L, accumulate L (L X)^T, then transpose back.
            right = (factors @ x).reshape(-1, n, 4, n).transpose(0, 3, 2, 1)
            k += factors.T @ right.reshape(-1, 4 * n)
        ar, ai, br, bi = np.hsplit(k, 4)
        g = _kramers(j - ar.T - 1j * ai.T, -br.T - 1j * bi.T)
        return g, block_diag(potential, potential), -0.5 * float(u @ u)


def _variation(frame, delta, valence, gv):
    """Energy and derivative of a common core, relative to frozen attachment.

    For core change D and one-electron ensemble V, the bare HF increment is
    Tr[D(F0 + G(V))] + Tr[D G(D)]/2. There is no V-V interaction. The
    classical bath responds to D+V, about the stationary N-electron field.
    """
    g, b, polar = frame.field(delta + valence)
    if gv is None:
        if np.any(delta):
            raise ValueError("initialize valence field at the frozen reference")
        gv = g
    change = np.vdot(delta, frame.fock + 0.5 * (g + gv)).real + polar
    return change, frame.fock + g + b, polar, gv


def _solve(frame, pair):
    """Variational energy difference relative to the frozen attachment."""
    from pyscf import lib

    start = perf_counter()
    n = len(frame.fock) // 2
    if pair.shape != (2 * n, 2) or not np.isfinite(pair).all():
        raise ValueError("expected a Kramers doublet")
    valence = 0.5 * (pair @ pair.conj().T)
    if not (
        np.allclose(pair.conj().T @ pair, np.eye(2), rtol=0, atol=1e-10)
        and np.linalg.norm(frame.p0 @ pair) < 1e-9
        and np.allclose(
            valence, _kramers(valence[:n, :n], valence[:n, n:]), atol=1e-10, rtol=0
        )
    ):
        raise ValueError("expected an orthonormal, empty Kramers doublet")
    q = qr(pair, mode="full")[0][:, 2:]
    core = frame.p0
    diis = lib.diis.DIIS()
    diis.space = 10
    count = 2 * frame.nocc
    gv = None
    for cycle in range(1, 61):
        delta = core - frame.p0
        change, gradient, polar, gv = _variation(frame, delta, valence, gv)
        if cycle == 1:
            bare_polar = polar
        f = q.conj().T @ gradient @ q
        p = q.conj().T @ core @ q
        err = f @ p - p @ f
        residual = np.linalg.norm(err) / np.sqrt(2.0)
        if residual < 1e-7:
            energies, vectors = eigh(f)
            gap = energies[count] - energies[count - 1]
            if (
                gap > 0
                and np.linalg.norm(p - vectors[:, :count] @ vectors[:, :count].conj().T)
                < 1e-6
            ):
                break
        ext = diis.update(
            np.ascontiguousarray(f).view(float), np.ascontiguousarray(err).view(float)
        ).view(complex)
        c = q @ eigh(ext)[1][:, :count]
        core = c @ c.conj().T
    else:
        raise ArithmeticError("constrained spinor core relaxation did not converge")
    if not change <= bare_polar + 1e-9:
        raise ArithmeticError("constrained relaxation raised the energy")
    return float(change), dict(
        cycles=cycle,
        gradient_Ha=float(residual),
        gap_Ha=float(gap),
        exclusion=float(np.linalg.norm(core @ pair)),
        core_change=float(np.linalg.norm(delta)),
        frozen_Ha=float(np.vdot(valence, frame.fock).real),
        frozen_bath_Ha=bare_polar,
        relaxed_bath_Ha=polar,
        relaxation_Ha=float(change),
        wall_s=perf_counter() - start,
    )


def _pairs(orbs, bsp, h):
    from pyscf import gto

    if (
        h.shape != (24, 24)
        or not np.isfinite(h).all()
        or not np.allclose(h, h.conj().T, atol=1e-11, rtol=0)
    ):
        raise ValueError("expected Hermitian 24-state Hamiltonian")
    e, c = np.linalg.eigh(h)
    d = (abs(c[14:]) ** 2).sum(axis=0)
    if (
        max(d[:14]) >= 0.5
        or min(d[14:]) <= 0.5
        or np.max(abs(e[1::2] - e[::2])) > 1e-11
        or min(np.diff(e)[[1, 13, 15, 17]]) <= 1e-11
    ):
        raise ValueError("require isolated lowest 4f and two lowest 5d doublets")
    signs = np.repeat(ce_project._native(orbs, bsp)[-1], [6, 8, 4, 6])
    spin = (
        np.vstack(
            [
                block_diag(f, d)
                for f, d in zip(
                    gto.mole.sph2spinor_l(3), gto.mole.sph2spinor_l(2), strict=True
                )
            ]
        )
        * signs
    )
    return [spin @ c[:, i : i + 2] for i in (0, 14, 16)]


def shifts(gas, cluster, cg, active, orbs, bsp, h, *, bath=None):
    """Matched cluster-minus-gas relaxation for f0,d0,d1 in Ha.

    Transport exactly the same three crystal eigenpairs to both references.
    The closed core and explicit ligands are optimized without forcing a
    spin axis. The fixed-state shifts have no transition vertex or orbital
    mixing update. Do not sum them with separate self-energies.
    """
    start = perf_counter()
    if any(v.ndim != 2 or v.shape[1] != 12 for v in (cg, active)):
        raise ValueError("expected matched 4f and 5d frames")
    pairs = _pairs(orbs, bsp, np.asarray(h))
    values = []
    report = {}
    for name, mf, orbitals, ext in (
        ("gas", gas, cg, None),
        ("cluster", cluster, active, bath),
    ):
        frame = _Frame(mf, orbitals, ext)
        transform = block_diag(frame.active, frame.active)
        result = [_solve(frame, transform @ p) for p in pairs]
        values.append(np.array([x[0] for x in result]))
        report[name] = [x[1] for x in result]
        del frame
    report["wall_s"] = perf_counter() - start
    return values[1] - values[0], report
