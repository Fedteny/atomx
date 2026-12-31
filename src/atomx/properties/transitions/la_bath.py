"""A periodic removal spectrum coupled to a finite neutral La excitation.

The periodic solver supplies Bloch energies (eV), occupations in [0, 2],
real coefficient matrices and AO metrics. All k points have the same weight
and time-reversal-invariant momenta. No unoccupied band is selected by index
at the chemical potential. Input ligand shells must include every member.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from .la_ligands import isometry


def inverse_root(a):
    vals, vec = np.linalg.eigh(a)
    if not vals[0] > 1e-10:
        raise ValueError("singular orbital metric")
    return (vec / np.sqrt(vals)) @ vec.T


def periodic_shells(
    energies, occupations, coefficients, overlap, la_indices, o_indices
):
    """Return the O removal frame, the occupied spectrum and the La 5p origin.

    Separate the isolated 24-band shallow-core manifold from the valence.
    The leading three principal directions of each La p manifold define its
    shallow core. Average the four sites, preserving each complete triplet.
    """
    e, o, c, s = map(np.asarray, (energies, occupations, coefficients, overlap))
    if any(np.iscomplexobj(a) for a in (e, o, c, s)):
        raise ValueError("real time-reversal points required")
    nk, n = e.shape
    if (
        s.shape != (nk, n, n)
        or c.shape != s.shape
        or o.shape != e.shape
        or np.shape(la_indices) != (4, 6)
        or np.shape(o_indices) != (24,)
        or not np.all((o >= 0) & (o <= 2))
        or abs(o.sum() / nk - 114) > 1e-8
        or not np.all(np.diff(e, axis=1) >= -1e-9)
    ):
        raise ValueError("inconsistent conventional-cell bands")
    gap = e[:, 24].min() - e[:, 23].max()
    if not gap > 0 or o[:, :24].min() < 2 - 1e-8:
        raise ValueError("shallow-core sector is not isolated")
    np.testing.assert_allclose(
        c.transpose(0, 2, 1) @ s @ c,
        np.broadcast_to(np.eye(n), c.shape),
        rtol=0,
        atol=1e-8,
    )
    # Determine the radial p triplets in the on-site (k averaged) metric,
    # independently of the choice of eigenvectors in a degenerate band.
    a = (s @ c) * np.sqrt(o[:, None, :] / 2)
    core = []
    for idx in la_indices:
        v = a[:, idx, :24].transpose(0, 2, 1).reshape(-1, 6) / np.sqrt(nk)
        vals, vec = eigh(v.T @ v, s.mean(axis=0)[np.ix_(idx, idx)])
        if not vals[2] < vals[3]:
            raise ValueError("ambiguous La triplet")
        q = v @ vec[:, -3:] / np.sqrt(vals[-3:])
        core.append((np.sum((q * q) * e[:, :24].reshape(-1, 1)) / 3, vals[3], vals[2]))
    p = np.mean(core, axis=0)[0]
    frames = []
    weights = []
    for b, t in zip(a, s, strict=True):
        seed = b[o_indices, 24:].T @ inverse_root(t[np.ix_(o_indices, o_indices)])
        u, w = isometry(seed, min_weight=1e-10)
        frames.append(u)
        weights.append(w.min())
    frame = np.array(frames)
    offset = e[:, 24:] - p
    oxygen = np.einsum("kij,ki,kij->j", frame, offset, frame) / nk
    return (
        frame,
        offset,
        dict(
            core_gap_eV=gap,
            la5p_eV=p,
            la_weight_min=min(row[1] for row in core),
            la_rejected_max=max(row[2] for row in core),
            oxygen_weight_min=min(weights),
            cell_O2p_minus_La5p_eV=oxygen.mean(),
            site_eV=oxygen.reshape(8, 3).mean(axis=1).tolist(),
        ),
    )


def cage_frame(frames, kpoints, sites, images):
    """Project local real-space oxygen p triplets by their Bloch translations."""
    nk, n, no = frames.shape
    if (
        np.shape(sites) != (9,)
        or np.shape(images) != (9, 3)
        or np.shape(kpoints) != (nk, 3)
        or not np.all(np.array(images) == np.rint(images))
        or min(sites) < 0
        or max(sites) >= no // 3
    ):
        raise ValueError("incomplete nine-site Bloch map")
    columns = (np.array(sites)[:, None] * 3 + np.arange(3)).ravel()
    phase = np.exp(-2j * np.pi * np.asarray(kpoints) @ np.asarray(images).T)
    if np.max(abs(phase.imag)) > 1e-10:
        raise ValueError("complex k mesh")
    v = frames[:, :, columns] * np.repeat(phase.real, 3, axis=1)[:, None, :]
    v = v.reshape(nk * n, 27) / np.sqrt(nk)
    if np.max(abs(v.T @ v - np.eye(27))) > 1e-9:
        raise ValueError("aliased or incomplete oxygen images")
    return v


def bath_block(relative, frame):
    """One exact block-Lanczos step and the first omitted positive moment."""
    e = np.asarray(relative).ravel()
    b = np.asarray(frame)
    n = b.shape[1]
    if (
        b.shape[0] != len(e)
        or np.iscomplexobj(b)
        or not np.isfinite(e).all()
        or not np.max(abs(b.T @ b - np.eye(n))) < 1e-9
    ):
        raise ValueError("invalid spectral measure")
    x = e[:, None] * b
    r = x - b @ (b.T @ x)
    r -= b @ (b.T @ r)
    q, sv = isometry(r, min_weight=1e-20)
    both = np.column_stack([b, q])
    np.testing.assert_allclose(both.T @ both, np.eye(2 * n), atol=1e-9, rtol=0)
    h = both.T @ (e[:, None] * both)
    # Test propagating all signed off-diagonal spectral moments, not traces.
    scale = max(np.linalg.norm(h, 2), 1)
    err = []
    for power in range(5):
        exact = b.T @ (((e / scale) ** power)[:, None] * b)
        fitted = np.linalg.matrix_power(h / scale, power)[:n, :n]
        err.append(np.linalg.norm(exact - fitted, 2))
    if max(err[:4]) > 1e-9 or np.linalg.eigvalsh(exact - fitted)[0] < -1e-9:
        raise ArithmeticError("projected removal sum rule")
    return (h + h.T) / 2, dict(
        coupling_eV=np.sqrt(sv).tolist(),
        moment_scale_eV=scale,
        moment_residuals=err,
        edge_eV=np.linalg.eigvalsh(h)[[0, -1]].tolist(),
    )


def replace_holes(blocks, fo, fv, basis, bath, mode):
    """Replace O-p Fock only, optionally introduce external spectator holes.

    The bath is an *electron* energy relative to the periodic La 5p center.
    Its hole contribution to the excitation has the opposite sign. External
    particles retain the common fragment virtual Fock, with no excitonic
    attraction or reaction term on the additional hole rows.
    """
    nh, nv = len(fo), len(fv)
    m = nh * nv
    n = basis.shape[1]
    if (
        basis.shape[0] != nh - 3
        or blocks.shape != (2, m, m)
        or bath.shape != (2 * n, 2 * n)
        or mode not in ("center", "static", "dynamic")
        or not np.max(abs(basis.T @ basis - np.eye(n))) < 1e-9
        or not np.max(abs(bath - bath.T)) < 1e-9
    ):
        raise ValueError("incompatible fragment and bath")
    v = np.pad(basis, ((3, 0), (0, 0)))
    p = np.trace(fo[:3, :3]) / 3
    previous = v.T @ fo @ v - p * np.eye(n)
    change = bath[:n, :n] - previous
    if mode == "center":
        change = np.eye(n) * np.trace(change) / n
    diagonal = blocks - np.kron(v @ change @ v.T, np.eye(nv))
    if mode != "dynamic":
        return diagonal
    coupling = -np.kron(v @ bath[:n, n:], np.eye(nv))
    extra = np.kron(np.eye(n), fv - p * np.eye(nv)) - np.kron(bath[n:, n:], np.eye(nv))
    return np.stack([np.block([[a, coupling], [coupling.T, extra]]) for a in diagonal])
