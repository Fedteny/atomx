#!/usr/bin/env python3
"""Region-wise atomx-experiment residual scan: where does the theory lose shape?

For each scan + method, reuse the frozen-scoring best-shift normalized curves
(score_against ``_curves``) and report Pearson r in three physics regions:
  L3 window  -- main whiteline (multiplet + crystal field)
  satellite  -- [L3 peak + 5, split - 1] eV: p-d screened excitations, charge
                transfer satellites, plasmon sidebands (absent in static-kappa CI)
  L2 window  -- second edge (2p1/2 SOC + Coster-Kronig broadening)
plus satellite-strength asymmetry (integrated satellite / whiteline intensity).

Sizes the three development targets (dynamic screening / nonlocal d-d / continuum)
before any new physics is written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fp_xas_crosscheck_all import EXPERIMENTS, theory_curves  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402


def region_r(grid: np.ndarray, a: np.ndarray, b: np.ndarray, lo: float, hi: float) -> float | None:
    m = (grid >= lo) & (grid <= hi)
    if m.sum() < 20 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> None:
    rows = []
    for exp in EXPERIMENTS:
        c, label = exp["compound"], exp["label"]
        if c not in WINDOWS:
            continue
        w = WINDOWS[c]
        if exp["kind"] == "f2":
            w = {**w, "post": (734.0, 745.0)}
        E_raw, mu_raw = exp["loader"]()
        scan = extract(E_raw, mu_raw, w, label=label, source=exp["source"])
        E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
        for method, (E_th, mu_th) in theory_curves(c).items():
            res = score_against(E_x, mu_x, E_th, mu_th, w)
            grid, a, b = res["_curves"]
            l3m = (grid >= w["l3"][0]) & (grid <= w["l3"][1])
            l3_pk = float(grid[l3m][np.argmax(a[l3m])])
            sat = (l3_pk + 5.0, w["split"] - 1.0)
            satm = (grid >= sat[0]) & (grid <= sat[1])
            def inten(y):
                y = np.clip(y, 0, None)
                wl = np.trapezoid(y[l3m], grid[l3m])
                st = np.trapezoid(y[satm], grid[satm]) if satm.sum() > 5 else 0.0
                return wl, st
            wx, sx = inten(a)
            wt, st_ = inten(b)
            rows.append(dict(compound=c, label=label, method=method,
                             r_all=res["pearson_r"],
                             r_l3=region_r(grid, a, b, *w["l3"]),
                             r_sat=region_r(grid, a, b, *sat),
                             r_l2=region_r(grid, a, b, *w["l2"]),
                             sat_ratio_exp=round(sx / wx, 3) if wx else None,
                             sat_ratio_th=round(st_ / wt, 3) if wt else None,
                             branching_err=round(res["branching_th"] - res["branching_exp"], 3)))
    hdr = f"{'compound':<14s}{'scan':<24s}{'method':<14s}{'r_all':>7s}{'r_L3':>7s}{'r_sat':>7s}{'r_L2':>7s}" \
          f"{'satE%':>7s}{'satT%':>7s}{'dBr':>7s}"
    print(hdr)
    for r in rows:
        f = lambda v: f"{v:7.3f}" if v is not None else "      -"
        print(f"{r['compound']:<14s}{r['label']:<24s}{r['method']:<14s}{f(r['r_all'])}{f(r['r_l3'])}{f(r['r_sat'])}"
              f"{f(r['r_l2'])}{f(100*r['sat_ratio_exp'] if r['sat_ratio_exp'] is not None else None)}"
              f"{f(100*r['sat_ratio_th'] if r['sat_ratio_th'] is not None else None)}{f(r['branching_err'])}")
    print("\n=== region-mean r per method (windowed compounds) ===")
    for m in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == m]
        for key in ("r_all", "r_l3", "r_sat", "r_l2"):
            vals = [r[key] for r in sub if r[key] is not None]
            print(f"{m:<14s} {key}: {np.mean(vals):+.3f} (n={len(vals)})", end="  ")
        print()


if __name__ == "__main__":
    main()
