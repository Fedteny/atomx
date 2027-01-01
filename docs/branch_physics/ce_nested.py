"""Nested diagonal singlet CSFs in a common three-pair NTO frame.

All ranks freeze exactly the first three holes and three particles.
Only their first k paired promotions can contribute. The other selected
holes stay doubly occupied and their particles stay empty. No crossed
promotion or rotation into the six fixed orbitals is admitted.
"""

from __future__ import annotations

import numpy as np

from docs.branch_physics import ce_coherent

FRAME_PAIRS = 3


def evaluate(mf, occ, vir, density, *, bath, pairs):
    """Optimize k amplitudes and the same spectator space for k=1,2,3.

    The rank-k initial vector is the normalized projection of the same
    X+Y onto its first k promotions. With k=3 this recovers the joint
    three-pair calculation. Stability is checked in the allowed space.
    The common spectator constraint makes the spaces nested, but a local
    minimum still needs a comparison with the preceding rank.
    """
    if (
        isinstance(pairs, bool)
        or not isinstance(pairs, int)
        or not 1 <= pairs <= FRAME_PAIRS
    ):
        raise ValueError("expected one, two or three diagonal NTO pairs")
    s, occupied, virtual, w = ce_coherent._frame(
        mf, occ, vir, density, FRAME_PAIRS, bath
    )
    # Reject ambiguities in the entire hierarchy, even when the current
    # rank alone would not split the degenerate block.
    if np.any(-np.diff(w[:FRAME_PAIRS]) < 1e-8 * w[0]):
        raise ValueError("ambiguous nested NTO promotions")
    spectator = occupied[:, FRAME_PAIRS:]
    empty = virtual[:, FRAME_PAIRS:]
    fixed = np.column_stack((occupied[:, :FRAME_PAIRS], virtual[:, :FRAME_PAIRS]))
    free = np.column_stack((spectator, empty))
    exclusion = float(np.linalg.norm(free.T @ s @ fixed))
    if not exclusion < 1e-9:
        raise ArithmeticError("spectator space overlaps a frozen NTO")
    # _relax works with changes relative to the closed shell. Each
    # inactive selected hole has zero density change, including in the
    # bath source. Its two unchanged spin overlaps both equal one.
    h, p = occupied[:, :pairs], virtual[:, :pairs]
    c = w[:pairs] / np.linalg.norm(w[:pairs])
    f0 = mf.get_fock()
    interaction, r = ce_coherent._csf(mf.with_df, h, p)
    gap = np.diag(p.T @ f0 @ p - h.T @ f0 @ h)
    frozen = (c**2) @ gap + c @ interaction @ c
    off = c @ interaction @ c - (c**2) @ np.diag(interaction)
    position = mf.mol.intor_symmetric("int1e_r", comp=3)
    dipoles = np.sqrt(2) * np.diagonal(h.T @ position @ p, axis1=1, axis2=2)
    fractions = w**2 / (w @ w)
    report = dict(
        status="fixed NTO pairs",
        pairs=pairs,
        frame_pairs=FRAME_PAIRS,
        spectator_occupied=spectator.shape[1],
        spectator_virtual=empty.shape[1],
        frame_exclusion=exclusion,
        leading_fraction=float(fractions[0]),
        retained_fraction=float(fractions[:pairs].sum()),
        fractions=fractions.tolist(),
        frozen_Ha=float(frozen),
        off_diagonal_Ha=float(off),
        frozen_transition_dipole_au=(dipoles @ c).tolist(),
    )
    return ce_coherent._relax(
        mf,
        bath,
        s,
        f0,
        spectator,
        empty,
        h,
        p,
        c,
        interaction,
        r,
        dipoles,
        report,
        check_stability=True,
        optimize=pairs > 1,
    )
