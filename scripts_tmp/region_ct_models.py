#!/usr/bin/env python3
"""Does the CT-configuration model reach the satellite region? (smallest
distinguishing experiment before any new physics code)

Scores the EXISTING registered FP-B curves (with_ligands final-state CI:
2p5 3d^{n+1}, 2p5 3d^{n+2}L, ... up to 2 ligand holes) against the d-only
FP-Aci on the region decomposition for every scan of the compounds that have
FP-B curves. If CT configurations are the satellite's home, FP-B must beat
FP-Aci specifically in r_sat (it may lose r_L3 to the smaller 10Dq -- that
trade is itself the measurement).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fp_xas_atomx import OUT  # noqa: E402
from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402

MODELS = ["FP-Aci", "FP-B-lit", "FP-B-fll", "FP-B-JU-ci", "FP-B-JU-ci-2s", "FP-B-lit-aDC", "FP-B-lit-ci"]


def region_r(grid, a, b, lo, hi):
    m = (grid >= lo) & (grid <= hi)
    if m.sum() < 20 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> None:
    exps = [e for e in EXPERIMENTS if e["compound"] in WINDOWS]
    for e in exps:
        c = e["compound"]
        w = WINDOWS[c]
        if e["kind"] == "f2":
            w = {**w, "post": (734.0, 745.0)}
        E_raw, mu_raw = e["loader"]()
        scan = extract(E_raw, mu_raw, w, label=e["label"], source=e["source"])
        E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
        curves = {}
        for m in MODELS:
            zf = OUT / f"atomx_{m}_{c}.npz"
            if zf.exists():
                z = np.load(zf)
                curves[m] = (z["omega"] + ATOMX_L3_REF[c], z["mu"])
        if len(curves) < 2:
            continue
        print(f"\n{c} / {e['label']}")
        for m, (E_th, mu_th) in curves.items():
            res = score_against(E_x, mu_x, E_th, mu_th, w)
            grid, a, b = res["_curves"]
            l3m = (grid >= w["l3"][0]) & (grid <= w["l3"][1])
            l3_pk = float(grid[l3m][np.argmax(a[l3m])])
            sat = (l3_pk + 5.0, w["split"] - 1.0)
            def f(v):
                return f"{v:.3f}" if v is not None else "  -  "
            print(f"  {m:<14s} r_all={res['pearson_r']:.3f} r_L3={f(region_r(grid, a, b, *w['l3']))} "
                  f"r_sat={f(region_r(grid, a, b, *sat))} r_L2={f(region_r(grid, a, b, *w['l2']))} "
                  f"br_err={res['branching_th'] - res['branching_exp']:+.3f}")


if __name__ == "__main__":
    main()
