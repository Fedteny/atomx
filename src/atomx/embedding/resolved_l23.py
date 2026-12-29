#!/usr/bin/env python3
"""Eigen-resolved L2,3 stick spectra with per-line core-hole coupling.

``l23_spectrum`` returns the broadened spectrum only (Lanczos continued
fraction). For state-dependent dynamic screening (v2 of
``dynamic_screening``) each final-state line needs its own shake-up
strength S_a, derived from the 2p core-hole potential expectation. By the
Hellmann-Feynman theorem that expectation is dE_a/dx of the final-state
eigenvalues when the 2p-3d Slater integrals (``pd``) are scaled by (1+x) --
no new operator algebra, one extra diagonalisation at hole_dx.

Output sticks (energy relative to the thermal ground centroid, dipole
intensity thermal- and q-averaged, hole coupling o_a in eV) feed
``dynamic_screening.stick_comb_spectrum``.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from atomx.embedding.charge_transfer_multiplet import (
    KB_EV,
    BlockParameters,
    apply_dipole,
    build_block,
    ras_states,
)


@dataclass
class L23Sticks:
    """Eigen-resolved L2,3 absorption sticks (relative energies, eV)."""

    energy_eV: np.ndarray       # transition energy relative to ground centroid
    intensity: np.ndarray       # dipole stick weight (sum ~ sum rule)
    hole_coupling_eV: np.ndarray  # o_a = dE_a/dx|_0 of pd scaling (Hellmann-Feynman)


def l23_sticks(n_d: int, initial: BlockParameters, final: BlockParameters, *,
               with_ligands: bool = False, max_ligand_holes: int = 2,
               temperature_K: float = 300.0, boltzmann_cut: float = 1e-3,
               hole_dx: float = 1e-4, max_dim: int = 4096) -> L23Sticks:
    """Full-diagonalisation stick spectrum + per-line hole coupling.

    Falls back to raising for dimensions above ``max_dim`` (ligand-bath
    variants): the resolved path is meant for the d-only CI blocks.
    """
    st_i = ras_states(n_d, 6, max_ligand_holes, with_ligands)
    st_f = ras_states(n_d, 5, max_ligand_holes, with_ligands)
    Hi = build_block(st_i, initial)
    Hf = build_block(st_f, final)
    if Hi.shape[0] > max_dim or Hf.shape[0] > max_dim:
        raise ValueError(f"block too large for full diagonalisation ({Hi.shape}, {Hf.shape})")
    Eg, Vg = np.linalg.eigh(Hi.toarray())
    Ef, Vf = np.linalg.eigh(Hf.toarray())
    beta = 1.0 / (KB_EV * max(temperature_K, 1e-6))
    w = np.exp(-(Eg - Eg[0]) * beta)
    keep = w / w.sum() > boltzmann_cut
    Eg, Vg, w = Eg[keep], Vg[:, keep], w[keep] / w[keep].sum()
    e_ground = float(np.sum(w * Eg))

    # hole coupling by Hellmann-Feynman: dE/dx of a (1+x) scaling of all pd integrals.
    # Eigenvectors are matched by overlap before differencing: the multiplets are
    # degenerate, and sorted-order differencing misassigns states inside a
    # degenerate manifold once dx lifts the degeneracy.
    final_x = dataclasses.replace(final, pd={k: v * (1.0 + hole_dx) for k, v in final.pd.items()})
    Ef_x, Vf_x = np.linalg.eigh(build_block(st_f, final_x).toarray())
    o = np.zeros(len(st_f))
    used: set[int] = set()
    for a in range(len(st_f)):
        ov = np.abs(Vf_x.conj().T @ Vf[:, a])
        ov[list(used)] = -1.0
        b = int(np.argmax(ov))
        used.add(b)
        o[a] = (Ef_x[b] - Ef[a]) / hole_dx

    intensity = np.zeros(len(st_f))
    for vec, wt in zip(Vg.T, w, strict=True):
        for q in (-1, 0, 1):
            t = apply_dipole(vec, st_i, st_f, q)
            c = Vf.conj().T @ t
            intensity += wt * np.abs(c) ** 2
    return L23Sticks(energy_eV=Ef - e_ground, intensity=intensity, hole_coupling_eV=o)


def normalize_coupling(S_bar: float, o_eV: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Distribute the ln-rule budget S_bar over lines by hole-coupling magnitude.

    S_a = S_bar * |o_a| / mean_a(|o|): the intensity-weighted mean of S equals
    S_bar when the intensity weighting is uniform in |o|; sign-safe (the 2p-hole
    potential enters the final block attractively, so o_a is typically all
    negative with physically meaningful relative magnitudes).
    """
    om = np.abs(o_eV)
    o_bar = float(np.sum(a * om) / np.sum(a))
    if o_bar <= 0.0:
        raise ValueError(f"zero mean hole coupling magnitude {o_bar}")
    return S_bar * om / o_bar
