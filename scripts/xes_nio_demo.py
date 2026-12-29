#!/usr/bin/env python3
"""NiO L-edge off-resonance KH emission (XES limit) with the converged DMFT bath.

First production number for the XES engine: xes_sticks_blocked on the same
NiO core sector as rixs_p0 (eddmft_U8J1 bath), detuned above the whole
2p^5 intermediate manifold.  The A/B (bath on vs Vb -> 0) isolates the
DMFT-bath contribution to the emission satellites — the capability no
authority code has (FEFF/OCEAN have no bath degree of freedom on the
emission side).

Outputs: output/xes_nio/xes_nio.npz (sticks both modes) + xes_nio.json summary.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from atomx.embedding import core_spectra as cs
from atomx.embedding.dmft import slater_from_UJ
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table

PKL = Path.home() / "data/dmft/nio_pm/eddmft_U8J1.pkl"
OUT = Path.home() / "code/atomx/output/xes_nio"
OUT.mkdir(parents=True, exist_ok=True)

PD = {"F0pd": 7.5, "F2pd": 8.23, "G1pd": 6.43, "G3pd": 3.65}
ZETA_P, ZETA_D = 11.83, 0.11
EPS_P = -100.0
GAMMA = 0.3
TEMP = 0.0          # K; ground-state thermal averaging (blocked path supports T)


def sector(d, bath_on: bool):
    eps_imp = np.asarray(d["Hloc"], float) - float(d["edc"])
    eb, Vb, N0 = np.asarray(d["eb"], float), np.asarray(d["Vb"], float), int(d["N0"])
    if not bath_on:
        Vb = np.zeros_like(Vb)
    table = interaction_table(coulomb_cubic(slater_from_UJ(8.0, 1.0)))
    Wpd = cs.pd_coulomb(PD)
    st, H = cs.build_core_sector(N0 + 6, eps_imp, eb, Vb, table, Wpd,
                                 zeta_p=ZETA_P, zeta_d=ZETA_D,
                                 eps_p=EPS_P, core_window=(5, 6))
    return st, H


def intermediate_max(H, st):
    ncore = np.array([bin(s >> cs.NS).count("1") for s in st])
    i5 = np.where(ncore == 5)[0]
    return float(np.linalg.eigvalsh(H[np.ix_(i5, i5)]).max())


def analyze(w, a):
    sel = a > 1e-12 * a.max()
    w, a = w[sel], a[sel]
    elastic = float(a[w < 0.3].sum() / a.sum())
    dd = float(a[(w > 0.3) & (w < 3.0)].sum() / a.sum())
    ct = float(a[w >= 3.0].sum() / a.sum())
    first_sat = float(w[a > 0.01 * a.max()].min())
    return {"n_sticks": int(len(a)), "elastic_frac": elastic,
            "dd_frac": dd, "high_loss_frac": ct, "first_loss_eV": first_sat,
            "total_int": float(a.sum())}


def main() -> dict:
    t0 = time.time()
    with open(PKL, "rb") as fh:
        d = pickle.load(fh)
    td = cs.dipole_tensor()
    out = {}
    store = {}
    for label, bath_on in (("bath", True), ("nobath", False)):
        st, H = sector(d, bath_on)
        emax = intermediate_max(H, st)
        omega_in = emax + 3000.0   # far above the L3/L2 manifold: spread ~36 eV,
        #                            so per-state denominators agree to ~1% (closure gate)
        w_d, a_d, _ = cs.xes_sticks_blocked(H, st, td, omega_in, q_in=0, q_out=0,
                                            gamma=GAMMA, temperature=TEMP)
        w_c, a_c, _ = cs.xes_sticks_blocked(H, st, td, omega_in, q_in=0, q_out=0,
                                            closure=True, temperature=TEMP)
        s_d, s_c = analyze(w_d, a_d), analyze(w_c, a_c)
        s_d["closure_total_ratio"] = float(s_c["total_int"] / s_d["total_int"])
        out[label] = {"intermediate_max": emax, "detuned": s_d, "closure": s_c}
        store[f"w_{label}"] = w_d
        store[f"a_{label}"] = a_d
        print(f"[{label}] dim={H.shape[0]} emax={emax:.2f} "
              f"elastic={s_d['elastic_frac']:.3f} dd={s_d['dd_frac']:.3f} "
              f"high-loss={s_d['high_loss_frac']:.3f} "
              f"closure/detuned total={s_d['closure_total_ratio']:.4f}")
    np.savez(OUT / "xes_nio.npz", **store)
    out["wall_s"] = round(time.time() - t0, 1)
    (OUT / "xes_nio.json").write_text(json.dumps(out, indent=1))
    print("wall", out["wall_s"], "s ->", OUT)
    return out


if __name__ == "__main__":
    main()
