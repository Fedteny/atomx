#!/usr/bin/env python3
"""Score atomx / FEFF10 / OCEAN against the INDEPENDENT Kyushu NiO Ni-L TEY scans.

The BL-11 scoreboard (fp_xas_score.py) is one measurement.  These two
Kyushu TEY scans (NIMS MDR, 2017, CC-BY-NC-SA) were never used to tune
anything, so they are a genuine hold-out test of "better agreement with
experiment".  Identical conventions: 0.2 eV instrument Gaussian, one
rigid +-5 eV shift per (method, scan) maximising Pearson r, unit-area
normalisation over the NiO window after the 2:1 arctan step.

Usage: python scripts/fp_xas_crosscheck_kyushu.py
Outputs: output/fp_xas/crosscheck_kyushu.json, crosscheck_kyushu.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.fp_xas_experiment_features import WINDOWS
from scripts.fp_xas_experiment_features_ext import KYUSHU, extract, read_kyushu_tey
from scripts.fp_xas_score import gaussian

OUT = Path(__file__).resolve().parents[1] / "output/fp_xas"
L3_REF_EV = {"NiO": 854.0}


def theory_curves(name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{method: (E_eV, mu)} for the three contenders; NiO only here."""
    z = np.load(OUT / "atomx_FP-Aci_NiO.npz")
    atomx = (z["omega"] + L3_REF_EV[name], z["mu"])
    f = np.load(OUT / "feff" / "feff_l23.npz")
    feff = (f[f"{name}_E"], f[f"{name}_mu"])
    o = np.load(OUT / "ocean_NiO.npz")
    ocean = (o["E"], o["mu"])
    return {"atomx_FP-Aci": atomx, "FEFF10": feff, "OCEAN": ocean}


def score_against(E_x, mu_x, E_th, mu_th, w, *, fwhm=0.2, search=5.0) -> dict:
    """One rigid +-search eV shift maximising Pearson r; returns the metrics."""
    grid = np.arange(w["lo"], w["hi"], 0.02)
    yx = np.interp(grid, E_x, mu_x)
    order = np.argsort(E_th)
    fine = np.arange(np.min(E_th), np.max(E_th), 0.02)
    yt_f = gaussian(fine, np.interp(fine, E_th[order], np.asarray(mu_th)[order]), fwhm)
    onset_t = fine[np.argmax(yt_f >= 0.1 * yt_f.max())]
    onset_x = grid[np.argmax(yx >= 0.1 * yx.max())]
    guess = onset_x - onset_t
    best = (-2.0, guess)
    for sh in guess + np.arange(-search, search, 0.02):
        cand = np.interp(grid, fine + sh, yt_f, left=0.0, right=0.0)
        if cand.std() == 0:
            continue
        rr = float(np.corrcoef(yx, cand)[0, 1])
        if rr > best[0]:
            best = (rr, sh)
    shift = float(best[1])
    yt = np.interp(grid, fine + shift, yt_f, left=0.0, right=0.0)

    def norm(y):
        return y / np.trapezoid(np.clip(y, 0, None), grid)

    def branching(y):
        y = np.clip(y, 0, None)
        m = grid < w["split"]
        return float(np.trapezoid(y[m], grid[m]) / np.trapezoid(y, grid))

    def l2max(y):
        m = (grid >= w["l2"][0]) & (grid <= w["l2"][1])
        return float(grid[m][np.argmax(y[m])])

    a, b = norm(yx), norm(yt)
    l3x = grid[(grid >= w["l3"][0]) & (grid <= w["l3"][1])]
    l3x = float(l3x[np.argmax(yx[(grid >= w["l3"][0]) & (grid <= w["l3"][1])])])
    return {"shift_eV": round(shift, 3), "pearson_r": round(float(np.corrcoef(a, b)[0, 1]), 4),
            "nrms": round(float(np.sqrt(np.mean((a - b) ** 2)) / a.max()), 4),
            "L2_minus_L3_exp": round(l2max(a) - l3x, 3), "L2_minus_L3_th": round(l2max(b) - l3x, 3),
            "branching_exp": round(branching(a), 4), "branching_th": round(branching(b), 4),
            "_curves": (grid, a, b)}


def main() -> dict:
    name = "NiO"
    w = WINDOWS[name]
    report: dict = {"sample": name, "hold_out": "Kyushu TEY (NIMS MDR 2017), never used in fitting",
                    "conventions": "0.2 eV Gaussian; one rigid +-5 eV shift per (method, scan); "
                                   "unit area after 2:1 arctan step", "scans": {}}
    curves = theory_curves(name)
    scans = {}
    for d in KYUSHU[name]:
        path = Path.home() / "code/hyper-xas/xas-database/nims_raw_data" / d / "NiO_Ni-L.tey"
        E, y = read_kyushu_tey(path)
        scans[d[:8]] = extract(E, y, w, label=d[:8], source=str(path))
    for label, scan in scans.items():
        E_x = np.array(scan["energy_eV"])
        mu_x = np.array(scan["mu"])
        rec = {}
        for method, (E_th, mu_th) in curves.items():
            res = score_against(E_x, mu_x, E_th, mu_th, w)
            rec[method] = {k: v for k, v in res.items() if k != "_curves"}
            rec[method]["_curves"] = res["_curves"]
        report["scans"][label] = rec

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (label, rec) in zip(axes, report["scans"].items(), strict=True):
        g, a, _ = rec["atomx_FP-Aci"]["_curves"]
        ax.plot(g, a, "k", lw=1.8, label=f"Kyushu TEY {label}")
        for method, style in (("atomx_FP-Aci", dict(color="C3", lw=1.6)),
                              ("FEFF10", dict(color="C0", lw=1.2)),
                              ("OCEAN", dict(color="C1", lw=1.2))):
            g, _, b = rec[method]["_curves"]
            r = rec[method]["pearson_r"]
            ax.plot(g, b, label=f"{method}  r={r:.3f}", **style)
        ax.set_title(f"NiO Ni-L, hold-out {label}")
        ax.set_xlabel("photon energy (eV)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "crosscheck_kyushu.png", dpi=110)

    for rec in report["scans"].values():
        for method in rec:
            del rec[method]["_curves"]
    (OUT / "crosscheck_kyushu.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    r = main()
    for label, rec in r["scans"].items():
        print(f"== hold-out scan {label}")
        for method, res in rec.items():
            print(f"  {method:12s} r={res['pearson_r']:.4f}  nrms={res['nrms']:.4f}  "
                  f"B_th={res['branching_th']:.3f} (exp {res['branching_exp']:.3f})  "
                  f"L2-L3_th={res['L2_minus_L3_th']:.2f} (exp {res['L2_minus_L3_exp']:.2f})")
