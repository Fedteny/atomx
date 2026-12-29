#!/usr/bin/env python3
"""L2,3 spectra of closed-3d-shell (d10) ions: 2p -> 4s single-channel model.

For a d10 ion (e.g. Cu+ 3d10) the dipole cannot promote into the full 3d shell;
the lowest bound channel is 2p -> 4s, and the final state 2p5 3d10 4s1 on a closed
shell carries no internal multiplet structure: p-s exchange has no m-dependence
(the l=0 Gaunt kills the k=1 term; the k=0 part is a spin-dependent constant
absorbed into the edge energy), so the model spectrum is exactly the 2p
doublet

    E(j=3/2) = E_edge + delta_4s - zeta_h/2     (L3)
    E(j=1/2) = E_edge + delta_4s + zeta_h       (L2)
    strengths 2 : 1,  widths gamma_l3 / gamma_l2

plus an optional arctan continuum step at the 2p threshold.  The solid enters
only through ``delta_4s`` = mean Cu-4s on-site diagonal of the ABACUS H(R)
relative to the DF 4s orbital energy (the d analogue of the crystal field).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atomx.embedding.charge_transfer_multiplet import HARTREE_EV


@dataclass
class D10Atomic:
    """Dirac-Fock inputs for the d10 L-edge model (all energies eV)."""
    Z: int
    charge: int
    edge_eV: float          # Delta-SCF E(2p5 3d10 4s1) - E(2p6 3d10), barycentric
    zeta_h_eV: float        # (2/3) * DF 2p splitting of the final config
    r_ps_a0: float          # dipole radial <2p|r|4s> (for the sum rule)
    eps_4s_df_eV: float     # 4s orbital energy in the DF final config


def dirac_fock_d10(Z: int, *, ns: int = 120, r_max: float = 60.0, max_iter: int = 150) -> D10Atomic:
    """DF solve of [Ar-core] 3d10 and 2p5 3d10 4s1 for a d10 ion (same charge)."""
    from atomx import Atom, Basis
    from atomx.methods.dirac_fock import DiracFock
    from atomx.properties.transitions.multipole import radial_eL
    from atomx.types import NuclearModel

    charge = Z - 28
    p_sh = [((2, 1), 2), ((2, -2), 4)]           # 2p1/2, 2p3/2 (jj weights)
    base = "1s2 2s2 2p6 3s2 3p6 3d10"

    def solve(cfg: str):
        atom = Atom(Z, config=cfg, charge=charge, engine="bspline",
                    basis=Basis(ns=ns, ks=11, r_max=r_max))
        res = atom.solve(DiracFock(nuclear=NuclearModel.POINT), max_iter=max_iter).result
        if not res.converged:
            raise RuntimeError(f"Dirac-Fock did not converge for Z={Z} {cfg}")
        return res

    ini = solve(base)
    fin = solve("1s2 2s2 2p5 3s2 3p6 3d10 4s1")
    by = fin.orbitals_by_subshell()
    bsp = fin._bsp_data
    e = fin.orbital_energies

    pp = [((by[k][:2], g)) for k, g in p_sh]
    ss = ((by[(4, -1)][:2], 2),)
    pairs = [(x, y) for x in pp for y in ss]
    r = [(radial_eL(*a, *b, bsp, L=1), wa * wb) for (a, wa), (b, wb) in pairs]
    r_ps = abs(sum(v * g for v, g in r) / sum(g for _, g in r))
    edge = (fin.total_energy - ini.total_energy) * HARTREE_EV
    # Relaxed jj-resolved Delta-SCF splitting (Breit), same recipe as
    # charge_transfer_multiplet.delta_scf_2p_splitting: the orbital-energy
    # (Koopmans) value is 4-7 % too large for Ti-Cu (21.3 vs ~19.8 eV for Cu).
    from atomx.embedding.charge_transfer_multiplet import _pinned_2p_half
    eh = {}
    for occ in (1, 2):
        with _pinned_2p_half(occ):
            atom = Atom(Z, config="1s2 2s2 2p5 3s2 3p6 3d10 4s1", charge=charge,
                        engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max))
            res = atom.solve(DiracFock(nuclear=NuclearModel.POINT, breit=True),
                             max_iter=max_iter).result
        if not res.converged:
            raise RuntimeError(
                f"Delta-SCF 2p hole (2p1/2 occ {occ}) did not converge for Z={Z}"
            )
        eh[occ] = res.total_energy
    zeta_h = (2.0 / 3.0) * (eh[1] - eh[2]) * HARTREE_EV
    return D10Atomic(Z=Z, charge=charge, edge_eV=edge, zeta_h_eV=zeta_h,
                     r_ps_a0=r_ps, eps_4s_df_eV=e["4s1/2"] * HARTREE_EV)


def onsite_4s(run_dir, symbol: str = "Cu") -> float:
    """Mean Cu-4s (L=0, zeta=0) on-site diagonal of ABACUS H(R), in eV."""
    from atomx.embedding.abacus_hr import parse_layout, read_csr

    run_dir = Path(run_dir)
    out = next(run_dir.glob("OUT.*"))
    orb_dir = re.search(r"^\s*orbital_dir\s+(\S+)", (run_dir / "INPUT").read_text(), re.M)
    layout = parse_layout(run_dir / "STRU", orb_dir.group(1) if orb_dir else run_dir)
    H0 = read_csr(next(out.glob("data-HR-sparse_SPIN0.csr")))[(0, 0, 0)]
    idx = [i for i, (a, sp, L, z, _m) in enumerate(layout.labels) if sp == symbol and L == 0 and z == 0]
    if not idx:
        raise ValueError(f"no {symbol} 4s (L=0,z=0) basis function in {run_dir}")
    return float(np.mean([H0[i, i].real for i in idx]))


def d10_l23_spectrum(a: D10Atomic, delta_4s_eV: float, omega_eV: np.ndarray, *,
                     gamma_l3_eV: float, gamma_l2_eV: float,
                     step_weight: float = 0.0, step_width_eV: float = 1.0,
                     fano_q: float | None = None) -> np.ndarray:
    """2p doublet (+ optional continuum step) on the omega grid relative to the L3 line.

    fano_q: asymmetry parameter of a Fano profile replacing each Lorentzian
    (discrete 2p->4s exciton interfering with the 2p->epsilon s continuum).
    q = None (or inf) recovers the Lorentzian; q ~ 1 gives strong asymmetry.
    Unit-area form: f(eps) = (q+eps)^2 / (pi (1+q^2) (1+eps^2)),
    eps = 2 (E - E0) / gamma.
    """
    e_l3 = a.edge_eV + delta_4s_eV - a.zeta_h_eV / 2.0
    e_l2 = a.edge_eV + delta_4s_eV + a.zeta_h_eV
    spec = np.zeros_like(omega_eV)

    def line(e_rel, wgt, gm):
        if fano_q is None or math.isinf(fano_q):
            return wgt * (0.5 * gm / math.pi) / ((omega_eV - e_rel) ** 2 + (0.5 * gm) ** 2)
        eps = 2.0 * (omega_eV - e_rel) / gm
        q = fano_q
        return wgt * (q + eps) ** 2 / (math.pi * (1.0 + q * q) * gm * (1.0 + eps * eps))

    for e0, wgt, gm in ((e_l3, 2.0, gamma_l3_eV), (e_l2, 1.0, gamma_l2_eV)):
        spec += line(e0 - e_l3, wgt, gm)   # relative grid: L3 line at omega = 0
    if step_weight > 0.0:
        spec += step_weight * (0.5 + np.arctan(omega_eV / step_width_eV) / math.pi)
    return spec
