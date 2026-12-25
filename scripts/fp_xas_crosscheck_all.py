#!/usr/bin/env python3
"""Comprehensive hold-out scoring: atomx / FEFF10 / OCEAN vs EVERY available
experimental L2,3 spectrum of the four benchmark compounds in the hyper-xas
database.

Unlike fp_xas_crosscheck_kyushu.py (NiO only, 2 scans), this script sweeps all
independent measurements of rutile-TiO2, a-Fe2O3, NiO, CuO that the database
survey located (scripts_tmp/hyperxas_l_edge_inventory.md): multiple beamlines,
years, and techniques (TEY, XAS, f2).  Every scan of the same compound is a
fresh hold-out: none of them entered any tuning decision.

Conventions are frozen and identical for all (method, scan) pairs: 0.2 eV
instrument Gaussian, one rigid +-5 eV shift maximising Pearson r (onset-guess
centred), unit-area normalisation over the compound window after the 2:1
arctan step.  Uncalibrated spectra (CGS2024 f2) are admissible because the
rigid shift absorbs the calibration error; they are tagged in the output.

Usage: python scripts/fp_xas_crosscheck_all.py
Outputs: output/fp_xas/crosscheck_all.json, crosscheck_all.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import (  # noqa: E402
    KYUSHU,
    KYUSHU_FILE,
    WINDOWS,
    extract,
    read_cgs2024_f2,
    read_cu_csv,
    read_kyushu_tey,
)

OUT = HERE.parent / "output" / "fp_xas"
ROOT_NIMS = Path.home() / "code/hyper-xas/xas-database/nims_raw_data"
ROOT_ZENODO = Path.home() / "code/hyper-xas/xas-database/zenodo"

#: Theory absolute-energy anchors (tabulated L3 maxima; the +-5 eV corr-max
#: search absorbs the residual; the onset guess does not rely on these).
ATOMX_L3_REF = {"rutile-TiO2": 460.0, "a-Fe2O3": 709.5, "NiO": 854.0, "CuO": 931.5}
OCEAN_FILE = {"rutile-TiO2": "ocean_rutile.npz", "a-Fe2O3": "ocean_a-Fe2O3.npz",
              "NiO": "ocean_NiO.npz", "CuO": "ocean_CuO.npz"}


def theory_curves(name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{method: (E_eV, mu)} for the three contenders for one compound."""
    z = np.load(OUT / f"atomx_FP-Aci_{name}.npz")
    atomx = (z["omega"] + ATOMX_L3_REF[name], z["mu"])
    f = np.load(OUT / "feff" / "feff_l23.npz")
    feff = (f[f"{name}_E"], f[f"{name}_mu"])
    o = np.load(OUT / OCEAN_FILE[name])
    ocean = (o["E"], o["mu"])
    return {"atomx_FP-Aci": atomx, "FEFF10": feff, "OCEAN": ocean}


# ---------------------------------------------------------------------------
# Experimental spectrum registry.  Each entry: compound (== theory/window key),
# label, source tag, and a zero-arg loader returning (E, mu).
# ---------------------------------------------------------------------------
def _kyushu(compound: str, uuid: str):
    return lambda: read_kyushu_tey(ROOT_NIMS / uuid / KYUSHU_FILE[compound])


EXPERIMENTS: list[dict] = [
    # Kyushu Synchrotron TEY (NIMS MDR, 2017, CC-BY-NC-SA)
    *[{"compound": c, "label": f"Kyushu {u[:8]}", "source": "Kyushu TEY 2017",
       "loader": _kyushu(c, u), "kind": "TEY"}
      for c, uuids in KYUSHU.items() for u in uuids],
    # CGS2024 Fe-L (Zenodo 10823180, Lee 2009 f2; energy scale uncalibrated,
    # lineshape reference only -- admissible because of the rigid shift).
    {"compound": "a-Fe2O3", "label": "CGS2024 hematite", "source": "CGS2024 f2 (uncalib.)",
     "loader": lambda: read_cgs2024_f2("hematite"), "kind": "f2"},
    # Cu L2,3 XAS (Zenodo 18142209, EELS-multichannel averages rebinned 0.1 eV).
    {"compound": "CuO", "label": "zenodo18142209 CuO", "source": "Zenodo 18142209 XAS",
     "loader": lambda: read_cu_csv("CuO"), "kind": "XAS"},
]


def _bl11_experiments() -> list[dict]:
    """BL-11 reference-beamtime channels (inventory 2026-12-25: .dat scans carry
    PEY/TEY/PFY).  PEY is the scoreboard's tuning witness -- a pipeline-consistency
    check, NOT a hold-out; TEY is a second channel of the same beamtime."""
    from atomx.reference_data.soft_xray_l_edge import find_bl11_l_edges

    scans = find_bl11_l_edges(ROOT_NIMS)
    exps = []
    for name in ("rutile-TiO2", "a-Fe2O3", "NiO", "CuO"):
        s = scans[name]
        for ch in ("PEY", "TEY"):
            exps.append({"compound": name, "label": f"BL-11 {ch}", "kind": ch,
                         "source": "BL-11 reference beamtime (not hold-out)",
                         "loader": lambda s=s, ch=ch: (s.energy_eV, s.yields[ch])})
    return exps


EXPERIMENTS.extend(_bl11_experiments())


def main() -> dict:
    results: list[dict] = []
    for exp in EXPERIMENTS:
        c, label = exp["compound"], exp["label"]
        if c not in ATOMX_L3_REF:
            print(f"{c:<14s} {label:<24s} SKIP (no atomx theory yet)")
            continue
        w = WINDOWS[c]
        if exp["kind"] == "f2":
            # CGS2024 f2 spans only 690-750 eV: shrink the post-edge window
            # (B and peak positions are scale-free; the rigid shift absorbs it).
            w = {**w, "post": (734.0, 745.0)}
        E_raw, mu_raw = exp["loader"]()
        scan = extract(E_raw, mu_raw, w, label=label, source=exp["source"])
        E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
        row: dict = {"compound": c, "label": label, "source": exp["source"], "kind": exp["kind"]}
        for method, (E_th, mu_th) in theory_curves(c).items():
            row[method] = score_against(E_x, mu_x, E_th, mu_th, w)
        results.append(row)
        rs = "  ".join(f"{m} r={row[m]['pearson_r']:.3f}" for m in ("atomx_FP-Aci", "OCEAN", "FEFF10"))
        print(f"{c:<14s} {label:<24s} {rs}")

    OUT.mkdir(parents=True, exist_ok=True)
    clean = []
    for row in results:
        out = {}
        for k, v in row.items():
            out[k] = {m: vv for m, vv in v.items() if m != "_curves"} if isinstance(v, dict) else v
        clean.append(out)
    (OUT / "crosscheck_all.json").write_text(json.dumps(clean, indent=1))

    # Aggregate: per-compound means and paired wins across scans.
    methods = ["atomx_FP-Aci", "OCEAN", "FEFF10"]
    print("\n=== per-compound mean Pearson r ===")
    summary: dict[str, dict[str, float]] = {}
    for c in sorted({r["compound"] for r in results}):
        sub = [r for r in results if r["compound"] == c]
        summary[c] = {m: float(np.mean([r[m]["pearson_r"] for r in sub])) for m in methods}
        print(f"{c:<14s} " + "  ".join(f"{m}={summary[c][m]:.3f}" for m in methods))
    all_rows = results
    print("\n=== paired comparison across all scans (n=%d) ===" % len(all_rows))
    for a, b in (("atomx_FP-Aci", "OCEAN"), ("atomx_FP-Aci", "FEFF10"), ("OCEAN", "FEFF10")):
        da = np.array([r[a]["pearson_r"] - r[b]["pearson_r"] for r in all_rows])
        wins = int((da > 0).sum())
        print(f"{a} - {b}: mean {da.mean():+.4f}  wins {wins}/{len(all_rows)}")
    (OUT / "crosscheck_all.json").write_text(json.dumps(
        {"results": clean, "summary": summary}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    compounds = sorted({r["compound"] for r in results})
    fig, axes = plt.subplots(len(compounds), 1, figsize=(9, 3.1 * len(compounds)))
    styles = {"atomx_FP-Aci": dict(color="C3", lw=1.6), "OCEAN": dict(color="C1", lw=1.2),
              "FEFF10": dict(color="C0", lw=1.1)}
    for ax, c in zip(axes, compounds, strict=True):
        for r in [x for x in results if x["compound"] == c]:
            g, a, _ = r["atomx_FP-Aci"]["_curves"]
            ax.plot(g, a, "k", lw=1.4, alpha=0.75, label=f"exp {r['label']}")
            for m in methods:
                g, _, b = r[m]["_curves"]
                ax.plot(g, b, label=f"{m} r={r[m]['pearson_r']:.3f}", **styles[m])
        ax.set_title(f"{c} — all independent hold-out scans")
        ax.set_xlabel("photon energy (eV)")
        ax.legend(fontsize=6.5, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "crosscheck_all.png", dpi=110)
    return summary


if __name__ == "__main__":
    main()
