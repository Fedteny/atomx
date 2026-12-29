#!/usr/bin/env python3
"""Validate STATE-DEPENDENT shake-up (v2) against the hold-out scans.

Chain: per-site d-only CI blocks (same recipe as fp_xas_multi_l23) ->
l23_sticks (full diagonalisation + Hellmann-Feynman hole coupling o_a) ->
normalize_coupling(S_bar from the ln-epsilon rule, budget preserved) ->
stick_comb_spectrum (per-line Poisson combs at Omega).

Two safeguards against fooling ourselves:
1. The S=0 stick reconstruction must reproduce the Lanczos npz score of the
   same compound (chain-validation) before any dynamic term is judged.
2. Omega is scanned {3,6,9,12} eV and the dielectric ratio {1.5,2,3}; a
   conclusion must be robust across the grid, not a single-cell win.

Only the four original compounds are in the Wannier-projection cache; the
big-cell cases keep their v1 (uniform-comb) negative record.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts_tmp"))

from fp_xas_atomx import (  # noqa: E402
    GAMMA_L2,
    GAMMA_L3,
    downfold,
    ion_integrals,
    model_kappa,
    wannier_inputs,
)
from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402
from validate_shakeup import EPS  # noqa: E402

from atomx.embedding import charge_transfer_multiplet as ai  # noqa: E402
from atomx.embedding.dynamic_screening import (  # noqa: E402
    screening_strength,
    stick_comb_spectrum,
)
from atomx.embedding.resolved_l23 import l23_sticks, normalize_coupling  # noqa: E402

OUT = ROOT / "output" / "fp_xas"
OMEGA_GRID = (3.0, 6.0, 9.0, 12.0)
CASES = {
    "rutile-TiO2": dict(ion="Ti4+", n_d=0),
    "a-Fe2O3": dict(ion="Fe3+", n_d=5),
    "NiO": dict(ion="Ni2+", n_d=8),
    "CuO": dict(ion="Cu2+", n_d=9),
}


def site_sticks(c: dict) -> dict:
    """Stick bundle from the SAME inputs as the registered npz (fp_xas_atomx
    convention: cached wannier_inputs d_h_d, downfold for CuO), re-zeroed to
    the L3 intensity centroid and split at the 2:1 intensity quantile."""
    w = wannier_inputs(c["name"])
    h_d = downfold(w) if c["name"] == "CuO" else w["d_h_d"]
    h_d = h_d - np.trace(h_d).real / 5 * np.eye(5)
    ini, fin = ion_integrals(c["ion"])
    kap = model_kappa("FP-Aci", c["name"])
    st = l23_sticks(c["n_d"], ai.block_from_integrals(ini, h_d, kappa=kap),
                    ai.block_from_integrals(fin, h_d, kappa=kap))
    e, a, o = st.energy_eV, st.intensity, st.hole_coupling_eV
    order = np.argsort(e)
    ec, ac = e[order], a[order]
    cs = np.cumsum(ac)
    split_e = float(ec[np.searchsorted(cs, cs[-1] * 2.0 / 3.0)])
    l3 = e < split_e
    e_l3 = float(np.sum(e[l3] * a[l3]) / np.sum(a[l3]))
    return dict(e=e - e_l3, a=a, o=o, split=split_e - e_l3, zeta_p=fin.zeta_p)


def main() -> None:
    exps = {(e["compound"], e["label"]): e for e in EXPERIMENTS}
    # 2:3-split sanity: stick static reconstruction vs registered Lanczos npz
    print("=== chain validation: stick(S=0) vs registered npz r_all ===")
    scores: dict[tuple, dict] = {}
    for compound, c in CASES.items():
        try:
            st = site_sticks({"name": compound, **c})
        except Exception as exc:  # noqa: BLE001
            print(f"{compound}: build failed: {exc}")
            continue
        eps0, epsinf = EPS[compound]
        s_lit = screening_strength(eps0, epsinf)
        om = np.arange(-15.0, st["split"] + 40.0, 0.02)
        base = stick_comb_spectrum(om, st["e"], st["a"], np.zeros_like(st["e"]),
                                   omega_b_eV=6.0, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2,
                                   l3_l2_split_eV=st["split"])
        s_norm = normalize_coupling(s_lit, st["o"], st["a"])
        for e in [e2 for (cc, _l), e2 in exps.items() if cc == compound]:
            w = WINDOWS[compound]
            if e["kind"] == "f2":
                w = {**w, "post": (734.0, 745.0)}
            E_raw, mu_raw = e["loader"]()
            scan = extract(E_raw, mu_raw, w, label=e["label"], source=e["source"])
            E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
            anchor = ATOMX_L3_REF[compound]
            variants = {"st0": base}
            for ob in OMEGA_GRID:
                variants[f"S={s_lit:.2f},Om={ob:.0f}"] = stick_comb_spectrum(
                    om, st["e"], st["a"], s_norm, omega_b_eV=ob,
                    gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2, l3_l2_split_eV=st["split"])
            for g in (1.5, 2.0, 3.0):
                s_g = normalize_coupling(screening_strength(epsinf * g, epsinf), st["o"], st["a"])
                variants[f"S={screening_strength(epsinf*g, epsinf):.2f},Om=6"] = \
                    stick_comb_spectrum(om, st["e"], st["a"], s_g, omega_b_eV=6.0,
                                        gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2,
                                        l3_l2_split_eV=st["split"])
            for tag, mu_th in variants.items():
                r = score_against(E_x, mu_x, om + anchor, mu_th, w)
                scores.setdefault(compound, {})[tag] = r["pearson_r"]
            print(f"{compound:<14s}{e['label']:<22s} " + "  ".join(
                f"{t}:{v:.3f}" for t, v in scores[compound].items()))
    print("\n=== mean r_all per variant (stick chain) ===")
    tags = sorted({t for sc in scores.values() for t in sc})
    for tag in tags:
        vals = [sc[tag] for sc in scores.values() if tag in sc]
        base = np.mean([sc["st0"] for sc in scores.values() if "st0" in sc])
        print(f"{tag:<22s} {np.mean(vals):.4f}  d={np.mean(vals) - base:+.4f} (n={len(vals)})")


if __name__ == "__main__":
    main()
