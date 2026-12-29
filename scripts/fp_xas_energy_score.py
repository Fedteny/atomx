#!/usr/bin/env python3
"""Zero-parameter energy alignment score for the L2,3 hold-out board.

The frozen Pearson-r convention (see fp_xas_crosscheck_all.py) is a *shape* score:
an onset-anchored corr-max rigid shift inside +-5 eV absorbs every constant error
(Fermi level, core-level position, self-energy offset). This script measures what
that shift hides: with NO shift allowed, the absolute deviations of

  (a) the L3 whiteline peak position, and
  (b) the L3-L2 whiteline splitting (E_L2_peak - E_L3_peak)

between theory and experiment, per scan and per method (atomx / FEFF10 / OCEAN).

Expectation recorded in docs: FEFF10 on Cu compounds should expose its ~44 eV
whiteline offset here, which the shape score reports as a mild r deficit.

Run with the repo .venv from the repo root:
    PYTHONPATH=/data/code/atomx .venv/bin/python scripts/fp_xas_energy_score.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from fp_xas_crosscheck_all import (  # noqa: E402
    ATOMX_L3_REF,
    EXPERIMENTS,
    WINDOWS,
    theory_curves,
)
from fp_xas_crosscheck_kyushu import extract  # noqa: E402


def peak_position(energy: np.ndarray, mu: np.ndarray, window: tuple[float, float]) -> float:
    """Energy of max mu inside the window (raw grid point; spectra are dense/smooth)."""
    mask = (energy >= window[0]) & (energy <= window[1])
    if mask.sum() < 3:
        return float("nan")
    e, y = energy[mask], mu[mask]
    return float(e[np.argmax(y)])


def main() -> None:
    rows = []
    for exp in EXPERIMENTS:
        c = exp["compound"]
        if c not in ATOMX_L3_REF:
            continue
        w = WINDOWS[c]
        if exp["kind"] == "f2":
            w = {**w, "post": (734.0, 745.0)}
        try:
            scan = extract(np.array(exp["loader"]()[0]), np.array(exp["loader"]()[1]), w,
                           label=exp["label"], source=exp["source"])
        except Exception:  # noqa: BLE001 - skip unloadable scans, same spirit as the board
            continue
        e_x = np.array(scan["energy_eV"])
        mu_x = np.array(scan["mu"])
        exp_l3 = peak_position(e_x, mu_x, w["l3"])
        exp_l2 = peak_position(e_x, mu_x, w["l2"])
        if np.isnan(exp_l3) or np.isnan(exp_l2):
            continue
        for method, (e_th, mu_th) in theory_curves(c).items():
            th_l3 = peak_position(e_th, mu_th, w["l3"])
            th_l2 = peak_position(e_th, mu_th, w["l2"])
            rows.append(dict(compound=c, label=exp["label"], method=method,
                             d_l3=th_l3 - exp_l3, split_th=th_l2 - th_l3,
                             split_exp=exp_l2 - exp_l3))
    print(f"{'compound':<14s} {'scan':<24s} {'method':<14s} {'dL3/eV':>8s} {'split_th':>9s} "
          f"{'split_exp':>10s} {'dsplit/eV':>10s}")
    for r in rows:
        print(f"{r['compound']:<14s} {r['label']:<24s} {r['method']:<14s} {r['d_l3']:>+8.2f} "
              f"{r['split_th']:>9.2f} {r['split_exp']:>10.2f} {r['split_th'] - r['split_exp']:>+10.2f}")
    print("\n=== mean |dL3| and |dsplit| per method (n scans) ===")
    for m in ("atomx_FP-Aci", "atomx_FP-A80", "OCEAN", "FEFF10"):
        sel = [r for r in rows if r["method"] == m and not np.isnan(r["d_l3"])]
        if not sel:
            continue
        dl3 = np.array([r["d_l3"] for r in sel])
        dsp = np.array([r["split_th"] - r["split_exp"] for r in sel])
        print(f"{m:<14s} n={len(sel):<3d} mean|dL3|={np.abs(dl3).mean():6.2f} eV "
              f"(signed {dl3.mean():+6.2f})   mean|dsplit|={np.abs(dsp).mean():5.2f} eV "
              f"(signed {dsp.mean():+5.2f})")


if __name__ == "__main__":
    main()
