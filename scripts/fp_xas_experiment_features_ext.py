#!/usr/bin/env python3
"""FP0-ext: extended measured L2,3 benchmark set beyond the BL-11 four.

Sources (all read from the caller's copies, never vendored):

* Kyushu Synchrotron Light Research Center TEY scans (NIMS MDR, 2017,
  CC-BY-NC-SA): NiO Ni-L (2 independent scans), LiCoO2 Co-L (2),
  rutile-TiO2 Ti-L (2).  Two-column ``E<TAB>Intensity`` files.
* Corrales et al. (2024, arXiv:2402.06726) Fe-L products (Zenodo 10823180,
  kkcalc ``*_input.dat`` = absorption measured by Lee et al. 2009, given
  as eV/f2).  README cautions the energy scale is NOT calibrated; use
  these as lineshape references only.
* Cu L2,3 XAS (Zenodo 18142209, "Data For Supervised Machine Learning
  Prediction of the Cu Oxidation State from EELS Spectra"): CuO, Cu2O,
  Cu metal as CSV (multichannel averages with duplicated energy rows,
  rebinned here to ~0.1 eV).

The extraction conventions (pre-edge line, edge-jump normalisation, 2:1
arctan step, feature windows, branching ratio) are IDENTICAL to
``scripts/fp_xas_experiment_features.py`` so the numbers are directly
comparable with the BL-11 scoreboard.

Usage: python scripts/fp_xas_experiment_features_ext.py
Outputs: output/fp_xas/experiment_features_ext.json, experiment_l23_ext.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atomx.reference_data.soft_xray_l_edge import normalise_l23
from scripts.fp_xas_experiment_features import features

ROOT_NIMS = Path.home() / "code/hyper-xas/xas-database/nims_raw_data"
ROOT_ZENODO = Path.home() / "code/hyper-xas/xas-database/zenodo"
OUT = Path(__file__).resolve().parents[1] / "output/fp_xas"

# Kyushu TEY scan directories (two independent NiO reps etc.).
KYUSHU = {
    "NiO": ["6d8d2c63-6e40-4da5-a720-cdfd19f98914", "c7c8a33f-e754-4b87-8c4b-49b463e72b54"],
    "LiCoO2": ["5812be74-854f-47fc-b3e0-901c302ed0d1", "9d3101cf-ba6f-4c9d-aed3-26fc784e8d23"],
    "rutile-TiO2": ["2b5af702-e59d-42a2-a357-65960a63eeef", "fdd0d3e2-904f-4be1-b4bb-fae33e2bfc23"],
}
KYUSHU_FILE = {"NiO": "NiO_Ni-L.tey", "LiCoO2": "LiCoO2_Co-L.tey", "rutile-TiO2": "r-TiO2_Ti-L.tey"}

# CGS2024 Fe-L compounds (f2 = absorption, Lee et al. 2009 measurements).
CGS2024 = ["hematite", "fayalite", "lepidocrocite", "metallic_iron", "iron_sulfate"]
#: CGS2024 compound -> window key (hematite shares the a-Fe2O3 windows).
WINDOW_KEY = {"hematite": "a-Fe2O3"}
_CGS_TAR = ROOT_ZENODO / "10823180_CGS2024-FeL-data.tar.gz"

# Cu L2,3 XAS CSVs inside the zenodo 18142209 zip.
CU_ZIP = ROOT_ZENODO / ("18142209_Data_For_Supervised_Machine_Learning_Prediction_"
                        "of_the_Cu_Oxidation_State_from_EELS_Spectra_-20251224T090703Z-3-001.zip")
CU_FILES = {"CuO": "xas paper/CuO XAS.csv", "Cu2O": "xas paper/Cu2O XAS.csv",
            "Cu metal": "xas paper/Cu Metal XAS.csv"}

#: per-sample windows (eV): pre-edge, post-edge, L3, L2, L3/L2 split,
#: feature lo/hi.  Co windows from CoO chemistry (L3 ~779.7); Fe and Cu
#: reuse the BL-11 oxide windows; the uncalibrated CGS2024 spectra are
#: aligned by their own L3 maximum before feature extraction.
WINDOWS = {
    "rutile-TiO2": dict(ion="Ti4+ d0", pre=(441, 452), post=(490, 505), l3=(455, 462), l2=(462, 470),
                        split=462.0, lo=452.0, hi=475.0),
    "LiCoO2": dict(ion="Co3+ d6 LS", pre=(765, 775), post=(808, 830), l3=(775, 786), l2=(790, 802),
                   split=787.0, lo=775.0, hi=805.0),
    "NiO": dict(ion="Ni2+ d8", pre=(835, 848), post=(885, 920), l3=(850, 862), l2=(865, 876),
                split=863.0, lo=848.0, hi=880.0),
    "a-Fe2O3": dict(ion="Fe3+ d5", pre=(684, 702), post=(760, 800), l3=(703, 716), l2=(716, 730),
                    split=716.0, lo=702.0, hi=735.0),
    "fayalite": dict(ion="Fe2+ d6", pre=(684, 702), post=(760, 800), l3=(703, 716), l2=(716, 730),
                     split=716.0, lo=702.0, hi=735.0),
    "lepidocrocite": dict(ion="Fe3+ d5", pre=(684, 702), post=(760, 800), l3=(703, 716), l2=(716, 730),
                          split=716.0, lo=702.0, hi=735.0),
    "metallic_iron": dict(ion="Fe0 d8", pre=(684, 702), post=(760, 800), l3=(703, 716), l2=(716, 730),
                          split=716.0, lo=702.0, hi=735.0),
    "iron_sulfate": dict(ion="Fe (sulfate)", pre=(684, 702), post=(760, 800), l3=(703, 716), l2=(716, 730),
                         split=716.0, lo=702.0, hi=735.0),
    "CuO": dict(ion="Cu2+ d9", pre=(914, 927), post=(990, 1004), l3=(927, 940), l2=(946, 958),
                split=943.0, lo=927.0, hi=960.0),
    "Cu2O": dict(ion="Cu1+ d10", pre=(914, 927), post=(990, 1004), l3=(927, 940), l2=(946, 958),
                 split=943.0, lo=927.0, hi=960.0),
    "Cu metal": dict(ion="Cu0 d10", pre=(914, 927), post=(990, 1004), l3=(927, 940), l2=(946, 958),
                     split=943.0, lo=927.0, hi=960.0),
}


def read_kyushu_tey(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Two-column ``E<TAB>Intensity`` Kyushu TEY file."""
    data = np.loadtxt(path, skiprows=1)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1]


def read_cgs2024_f2(name: str) -> tuple[np.ndarray, np.ndarray]:
    """eV/f2 absorption from the Corrales 2024 tar (extracted on the fly)."""
    import tarfile

    member = f"CGS2024-FeL-data/kkcalc_products/{name}_kkcalc_input.dat"
    with tarfile.open(_CGS_TAR) as tf:
        f = tf.extractfile(member)
        if f is None:
            raise FileNotFoundError(member)
        data = np.loadtxt(f, skiprows=1)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1]


def read_cu_csv(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Cu XAS CSV from the zenodo zip, rebinned to ~0.1 eV (rows repeat)."""
    import zipfile

    with zipfile.ZipFile(CU_ZIP) as zf:
        text = zf.read(f"Data For Supervised Machine Learning Prediction of the Cu "
                       f"Oxidation State from EELS Spectra /{CU_FILES[name]}").decode("utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("Energy")]
    data = np.array([[float(c) for c in ln.split(",")] for ln in lines])
    # Rebin duplicated multichannel rows onto a 0.1 eV grid.
    e0, e1 = np.floor(data[:, 0].min() * 10) / 10, np.ceil(data[:, 0].max() * 10) / 10
    grid = np.arange(e0, e1 + 0.05, 0.1)
    idx = np.digitize(data[:, 0], grid)
    e, y = [], []
    for i in range(1, len(grid)):
        m = idx == i
        if m.sum():
            e.append(data[m, 0].mean())
            y.append(data[m, 1].mean())
    return np.array(e), np.array(y)


def extract(E: np.ndarray, y: np.ndarray, w: dict, label: str, source: str) -> dict:
    ok = np.isfinite(y)
    n = normalise_l23(E[ok], y[ok], pre_edge=w["pre"], post_edge=w["post"],
                      l3_window=w["l3"], l2_window=w["l2"], step_width_eV=1.0)
    peaks, B = features(n.energy_eV, n.mu, w)
    return {"label": label, "source": source,
            "L3_max_eV": n.l3_peak_eV, "L2_max_eV": n.l2_peak_eV,
            "L2_minus_L3_eV": round(n.l2_peak_eV - n.l3_peak_eV, 3),
            "branching_ratio": round(B, 4), "peaks": peaks,
            "edge_jump_raw": n.convention["edge_jump_raw"],
            "energy_eV": n.energy_eV.tolist(), "mu": n.mu.tolist()}


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"sources": {
        "kyushu_tey": {"root": str(ROOT_NIMS),
                       "license": "CC-BY-NC-SA (NIMS MDR, Kyushu Synchrotron Light Research Center, 2017)"},
        "cgs2024": {"archive": str(_CGS_TAR),
                    "note": "Lee et al. 2009 absorption via Corrales et al. 2024; "
                            "energy scale NOT calibrated (README caution) — lineshape only",
                    "license": "Zenodo Open Access"},
        "cu_xas": {"zip": str(CU_ZIP), "license": "Zenodo Open Access (CC-BY-NC?)"},
    }, "samples": {}}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- Kyushu TEY ---
    kyushu_recs = {}
    for sample, dirs in KYUSHU.items():
        w = WINDOWS[sample]
        recs = []
        for d in dirs:
            path = ROOT_NIMS / d / KYUSHU_FILE[sample]
            E, y = read_kyushu_tey(path)
            recs.append(extract(E, y, w, label=d[:8], source=str(path)))
        kyushu_recs[sample] = recs
        report["samples"][sample] = {"ion": w["ion"], "kind": "kyushu_tey", "scans": recs}

    # --- CGS2024 Fe-L ---
    for name in CGS2024:
        w = dict(WINDOWS[WINDOW_KEY.get(name, name)])
        # f2 tables span only 690-750 eV: the edge-jump "post" window
        # shrinks to (734, 745).  B and peak positions are scale-free, so
        # the arbitrary jump scale is harmless for a lineshape reference.
        w["post"] = (734.0, 745.0)
        E, y = read_cgs2024_f2(name)
        # Uncalibrated scale: rigidly shift so the L3 maximum lands on the
        # BL-11 a-Fe2O3 L3 (709.71 eV) before feature extraction.
        m3 = (w["l3"][0] <= E) & (w["l3"][1] >= E)
        l3_guess = float(E[m3][np.argmax(y[m3])])
        shift = 709.715 - l3_guess
        rec = extract(E + shift, y, w, label="CGS2024", source=f"{_CGS_TAR}:{name}")
        rec["energy_shift_applied_eV"] = round(shift, 3)
        report["samples"][name] = {"ion": w["ion"], "kind": "cgs2024", "scans": [rec]}

    # --- Cu L2,3 ---
    for name in CU_FILES:
        w = WINDOWS[name]
        E, y = read_cu_csv(name)
        rec = extract(E, y, w, label="zenodo18142209", source=f"{CU_ZIP}:{name}")
        report["samples"][name] = {"ion": w["ion"], "kind": "cu_xas", "scans": [rec]}

    # --- figure ---
    n = len(report["samples"])
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.8 * rows))
    for ax, (name, rec) in zip(axes.flat, report["samples"].items(), strict=False):
        w = WINDOWS[WINDOW_KEY.get(name, name)]
        for scan in rec["scans"]:
            E = np.array(scan["energy_eV"])
            mu = np.array(scan["mu"])
            m = (w["lo"] <= E) & (w["hi"] >= E)
            if mu[m].max() > 0:
                ax.plot(E[m], mu[m] / mu[m].max(), label=scan["label"], lw=0.9)
        b = rec["scans"][0]["branching_ratio"]
        ax.set_title(f"{name} ({rec['ion']})  B={b:.3f}", fontsize=9)
        ax.legend(fontsize=7)
        ax.set_xlabel("eV", fontsize=8)
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "experiment_l23_ext.png", dpi=110)

    (OUT / "experiment_features_ext.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    r = main()
    bl11 = {"rutile-TiO2": (458.00, 7.79, 0.356), "NiO": (854.05, 17.04, 0.817),
            "CuO": (931.06, 19.96, 0.798), "a-Fe2O3": (709.71, 13.13, 0.770)}
    for name, rec in r["samples"].items():
        for scan in rec["scans"]:
            print(f"{name:15s} {scan['label']:16s} L3 {scan['L3_max_eV']:8.2f}  "
                  f"L2-L3 {scan['L2_minus_L3_eV']:6.2f}  B {scan['branching_ratio']:.3f}")
        if name in bl11:
            l3, sp, b = bl11[name]
            s = rec["scans"][0]
            print(f"{'':15s} {'BL-11 reference':16s} L3 {l3:8.2f}  L2-L3 {sp:6.2f}  B {b:.3f}")
