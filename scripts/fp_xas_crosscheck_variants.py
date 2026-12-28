#!/usr/bin/env python3
"""Variant robustness on the independent hold-out scans (fp_xas_crosscheck_all registry).

Freezes the same conventions and asks which atomx model is most robust across
never-fitted measurements.  Recorded 2026-12-25 on the first 6-scan sweep:
bare DF (FP-A) is clearly worst (mean 0.855); screened variants cluster
(A80 0.893 / Aat 0.895 / Aci 0.894) -- the CI-derived kappa is not a decisive
win over the empirical 0.80 on this sample, an honest null result.  All remain
well above OCEAN 0.815 and FEFF10 0.490.

Usage: PYTHONPATH=<repo> python scripts/fp_xas_crosscheck_variants.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS, theory_curves  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402

OUT = HERE.parent / "output" / "fp_xas"
VARIANTS = ["FP-A", "FP-A80", "FP-Aat", "FP-Aci"]
BASELINES = ["FEFF10", "OCEAN"]


def variant_curve(name: str, v: str):
    z = np.load(OUT / f"atomx_{v}_{name}.npz")
    return z["omega"] + ATOMX_L3_REF[name], z["mu"]


def main() -> None:
    rows = []
    for exp in EXPERIMENTS:
        c = exp["compound"]
        if c not in ATOMX_L3_REF:
            continue
        w = WINDOWS[c]
        if exp["kind"] == "f2":
            w = {**w, "post": (734.0, 745.0)}
        E_raw, mu_raw = exp["loader"]()
        scan = extract(E_raw, mu_raw, w, label=exp["label"], source=exp["source"])
        E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
        row: dict = {"compound": c, "label": exp["label"]}
        for v in VARIANTS:
            try:
                row[v] = score_against(E_x, mu_x, *variant_curve(c, v), w)["pearson_r"]
            except FileNotFoundError:
                row[v] = None
        base = theory_curves(c)
        for m in BASELINES:
            if m not in base:
                row[m] = None
            else:
                row[m] = score_against(E_x, mu_x, *base[m], w)["pearson_r"]
        rows.append(row)
        have = [v for v in VARIANTS if row[v] is not None] + [m for m in BASELINES if row[m] is not None]
        print(f"{c:<13s} {exp['label']:<22s} "
              + "  ".join(f"{v}={row[v]:.3f}" for v in have))

    print("\nmeans over scans:")
    for v in VARIANTS + BASELINES:
        vals = [r[v] for r in rows if r[v] is not None]
        if vals:
            print(f"{v:<10s} {np.mean(vals):.4f}  (n={len(vals)})")


if __name__ == "__main__":
    main()
