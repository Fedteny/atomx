#!/usr/bin/env python3
"""Branching-ratio convention audit: how much of br_th - br_exp (~-0.05) is
convention (imposed 2:1 arctan step, clip-at-zero, split/window choice) vs
intrinsic model physics?

Deciding observation already in hand: on the Kyushu hold-out atomx err is
-0.049/-0.058 while FEFF10 is -0.51/-0.52 and OCEAN -0.35/-0.36 -- atomx is
closest to experiment by 6-10x.  This audit quantifies the remaining -0.05:

  A. br_exp with/without the imposed 2:1 arctan step (normalise_l23
     step_width_eV=None) -- if the true edge jump is not 2:1 the residual
     step bleeds asymmetrically into the L3/L2 windows.
  B. clip-at-zero on/off in the area integrals.
  C. split position +-2 eV sensitivity.
  D. atomx intrinsic branching from raw L23Sticks (no broadening, full
     energy separation) vs the scored window value -- separates window
     truncation from multiplet physics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402

from scripts.fp_xas_experiment_features import normalise_l23  # noqa: E402

OUT = ROOT / "output" / "fp_xas"
MAIN4 = ("rutile-TiO2", "a-Fe2O3", "NiO", "CuO")


def br_of(grid, y, split, *, clip=True):
    y = np.clip(y, 0, None) if clip else y
    m = grid < split
    return float(np.trapezoid(y[m], grid[m]) / np.trapezoid(y, grid))


def load_theory(compound: str):
    curves = {}
    p = OUT / f"atomx_FP-Aci_{compound}.npz"
    if p.exists():
        z = np.load(p)
        curves["atomx"] = (z["omega"] + ATOMX_L3_REF[compound], z["mu"])
    f = np.load(OUT / "feff" / "feff_l23.npz")
    if f"{compound}_E" in f.files:
        curves["FEFF10"] = (f[f"{compound}_E"], f[f"{compound}_mu"])
    o_name = "rutile" if compound == "rutile-TiO2" else compound
    o = np.load(OUT / f"ocean_{o_name}.npz")
    curves["OCEAN"] = (o["E"], o["mu"])
    return curves


def main() -> None:
    print("== A/B/C: experiment branching convention sensitivity ==")
    rows = []
    for e in EXPERIMENTS:
        c = e["compound"]
        if c not in MAIN4:
            continue
        w = WINDOWS[c]
        E_raw, mu_raw = e["loader"]()
        grid = np.arange(w["lo"], w["hi"], 0.02)
        try:
            n0 = normalise_l23(E_raw, mu_raw, pre_edge=w["pre"], post_edge=w["post"],
                               l3_window=w["l3"], l2_window=w["l2"], step_width_eV=1.0)
        except ValueError as exc:
            print(f"{e['label']:<22s} SKIP ({exc})")
            continue
        for step_w, tag in ((1.0, "step2:1"), (None, "nostep")):
            n = n0 if step_w == 1.0 else normalise_l23(
                E_raw, mu_raw, pre_edge=w["pre"], post_edge=w["post"],
                l3_window=w["l3"], l2_window=w["l2"], step_width_eV=None)
            yx = np.interp(grid, n.energy_eV, n.mu)
            rows.append((e["label"], tag, br_of(grid, yx, w["split"]),
                         br_of(grid, yx, w["split"], clip=False),
                         br_of(grid, yx, w["split"] - 2.0), br_of(grid, yx, w["split"] + 2.0)))
    print(f"{'scan':<22s} {'conv':<8s} {'br_base':>8s} {'br_noclip':>9s} "
          f"{'br_split-2':>10s} {'br_split+2':>10s}")
    for r in rows:
        print(f"{r[0]:<22s} {r[1]:<8s} {r[2]:8.4f} {r[3]:9.4f} {r[4]:10.4f} {r[5]:10.4f}")

    print("\n== scored br_th/br_exp (baseline score_against convention) ==")
    for e in EXPERIMENTS:
        c = e["compound"]
        if c not in MAIN4:
            continue
        w = WINDOWS[c]
        E_raw, mu_raw = e["loader"]()
        try:
            scan = extract(E_raw, mu_raw, w, label=e["label"], source=e["source"])
        except ValueError as exc:
            print(f"{e['label']:<22s} SKIP ({exc})")
            continue
        E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
        for mname, (E_th, mu_th) in load_theory(c).items():
            res = score_against(E_x, mu_x, E_th, mu_th, w)
            grid, a, b = res["_curves"]
            print(f"{e['label']:<22s} {mname:<8s} br_th={res['branching_th']:.4f} "
                  f"br_exp={res['branching_exp']:.4f} err={res['branching_th'] - res['branching_exp']:+.4f} "
                  f"| noclip th={br_of(grid, b, w['split'], clip=False):.4f} "
                  f"exp={br_of(grid, a, w['split'], clip=False):.4f}")

    print("\n== D: atomx intrinsic branching from raw sticks (NiO) ==")
    from fp_xas_atomx import ion_integrals, model_kappa, wannier_inputs

    from atomx.embedding import charge_transfer_multiplet as ai
    from atomx.embedding.resolved_l23 import l23_sticks

    h_d = np.array(wannier_inputs("NiO")["d_h_d"])
    h_d = h_d - np.trace(h_d).real / 5 * np.eye(5)
    ini, fin = ion_integrals("Ni2+")
    kap = model_kappa("FP-Aci", "NiO")
    st = l23_sticks(8, ai.block_from_integrals(ini, h_d, kappa=kap),
                    ai.block_from_integrals(fin, h_d, kappa=kap), with_ligands=False)
    e_rel = np.array(st.energy_eV)
    # L3/L2 separation: midpoint of the largest energy gap
    order = np.argsort(e_rel)
    es = e_rel[order]
    gap_i = int(np.argmax(np.diff(es)))
    split_stick = 0.5 * (es[gap_i] + es[gap_i + 1])
    a_st = np.array(st.intensity)
    m3 = e_rel < split_stick
    print(f"sticks: n={len(e_rel)} gap at {split_stick:.2f} eV  "
          f"br_intrinsic={a_st[m3].sum() / a_st.sum():.4f}  "
          f"(statistical 2:1 = {2 / 3:.4f})")


if __name__ == "__main__":
    main()
