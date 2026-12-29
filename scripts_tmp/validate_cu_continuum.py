#!/usr/bin/env python3
"""Continuum/Fano sensitivity for the d10 Cu scans (Cu metal 0.650 is the only
scan where atomx trails OCEAN; the simple doublet cannot express the metallic
asymmetric lineshape + rising continuum).

Scans the d10 model's two continuum knobs on the hold-out, frozen convention:
  step_weight x step_width_eV : 2p -> epsilon s threshold (arctan)
  fano_q                      : exciton-continuum interference asymmetry
                                (inf = Lorentzian; grid is a declared sensitivity
                                scan, not a fit -- no per-scan optimisation)
Grid is reported in full; a conclusion must hold across neighbours, not at a
single cell.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fp_xas_atomx import GAMMA_L2, GAMMA_L3  # noqa: E402
from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402

from atomx.embedding.d10_spectra import (  # noqa: E402
    d10_l23_spectrum,
    dirac_fock_d10,
    onsite_4s,
)

RUNS = Path("/data/runs/abacus_l23")
STEP_W = (0.0, 0.1, 0.25, 0.5)
STEP_WIDTH = (0.5, 1.0, 2.0)
FANO_Q = (np.inf, 3.0, 1.5, 0.7)


def main() -> None:
    a = dirac_fock_d10(29)
    exps = {(e["compound"], e["label"]): e for e in EXPERIMENTS}
    for compound, run in (("Cu metal", RUNS / "Cu metal"), ("Cu2O", RUNS / "Cu2O")):
        delta = onsite_4s(run) - a.eps_4s_df_eV
        w = WINDOWS.get(compound) or dict(lo=905.0, hi=975.0, l3=(925, 940), l2=(948, 962),
                                          split=943.0)
        om = np.arange(-8.0, 1.5 * a.zeta_h_eV + 40.0, 0.02)
        base = d10_l23_spectrum(a, delta, om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2)
        anchor = ATOMX_L3_REF[compound]
        scans = [e for (c, _l), e in exps.items() if c == compound]
        for e in scans:
            E_raw, mu_raw = e["loader"]()
            scan = extract(E_raw, mu_raw, w, label=e["label"], source=e["source"])
            E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
            r0 = score_against(E_x, mu_x, om + anchor, base, w)["pearson_r"]
            print(f"\n{compound} / {e['label']}  base r={r0:.3f}")
            print("  step scan (q=inf):")
            for sw in STEP_W:
                row = []
                for sww in STEP_WIDTH:
                    mu = d10_l23_spectrum(a, delta, om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2,
                                          step_weight=sw, step_width_eV=sww)
                    row.append(score_against(E_x, mu_x, om + anchor, mu, w)["pearson_r"])
                print(f"    sw={sw:<5} " + "  ".join(f"w={sww}:{r:.3f}" for sww, r in zip(STEP_WIDTH, row, strict=True)))
            print("  fano scan (step off):")
            for q in FANO_Q:
                mu = d10_l23_spectrum(a, delta, om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2,
                                      fano_q=None if np.isinf(q) else q)
                print(f"    q={q if not np.isinf(q) else 'inf'}: {score_against(E_x, mu_x, om + anchor, mu, w)['pearson_r']:.3f}")
            print("  best-joint (coarse, reported not adopted):")
            best = (0.0, None)
            for sw in STEP_W:
                for q in FANO_Q:
                    mu = d10_l23_spectrum(a, delta, om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2,
                                          step_weight=sw, step_width_eV=1.0,
                                          fano_q=None if np.isinf(q) else q)
                    r = score_against(E_x, mu_x, om + anchor, mu, w)["pearson_r"]
                    if r > best[0]:
                        best = (r, (sw, q))
            print(f"    r={best[0]:.3f} at (step={best[1][0]}, q={best[1][1]})")


if __name__ == "__main__":
    main()
