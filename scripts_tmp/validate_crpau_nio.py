#!/usr/bin/env python3
"""cRPA/linear-response-U ground state for NiO: reproject h_d from a PBE+U(U_lr)
ABACUS run and rescore, cross-validating 10Dq against the optical anchor.

Roadmap item 3, smallest distinguishing experiment: U_dd = 6.073 eV is the
QE hp.x DFPT linear-response value already in the pipeline
(output/fp_xas/nio_delta_from_J_ULR.json). If the PBE 10Dq underestimate is
a ground-state XC problem, PBE+U(U_lr) reprojection must (i) raise the
d-only 10Dq toward the optical 1.13 eV anchor and (ii) change the L3
sub-structure. Frozen scoring, region decomposition, both reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from fp_xas_atomx import ion_integrals, model_kappa, wannier_inputs  # noqa: E402
from fp_xas_crosscheck_all import ATOMX_L3_REF, EXPERIMENTS  # noqa: E402
from fp_xas_crosscheck_kyushu import score_against  # noqa: E402
from fp_xas_experiment_features_ext import WINDOWS, extract  # noqa: E402
from fp_xas_multi_l23 import sum_spectrum  # noqa: E402

from atomx.embedding import charge_transfer_multiplet as ai  # noqa: E402
from atomx.embedding.wannier_l23 import (  # noqa: E402
    cf_summary,
    cluster_one_body,
    projected_wannier,
)

PBEU_RUN = Path("/data/runs/abacus_l23/NiO_PBEU")
OUT = ROOT / "output" / "fp_xas"
OPTICAL_10DQ_EV = 1.13   # NiO optical anchor (docs/FP_XAS_L23_zh.md line 78)


def aci_spectrum(h_d: np.ndarray):
    """FP-Aci spectrum from a cluster h_d, fp_xas_multi_l23 registered convention
    (global-centroid removal, probe onset, split_point cut)."""
    ini, fin = ion_integrals("Ni2+")
    kap = model_kappa("FP-Aci", "NiO")
    h = h_d - np.trace(h_d).real / 5 * np.eye(5)
    bis = [ai.block_from_integrals(ini, h, kappa=kap)]
    bfs = [ai.block_from_integrals(fin, h, kappa=kap)]
    return sum_spectrum(8, bis, bfs, fin.zeta_p)


def region_r(grid, a, b, lo, hi):
    m = (grid >= lo) & (grid <= hi)
    if m.sum() < 20 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return None
    return float(np.corrcoef(a[m], b[m])[0, 1])


def main() -> None:
    print("PBE baseline: registered wannier_inputs('NiO') h_d ...", flush=True)
    h_pbe = np.array(wannier_inputs("NiO")["d_h_d"])
    om_pbe, sp_pbe, _cut = aci_spectrum(h_pbe)
    print("reprojecting PBE+U(U_lr) ground state ...", flush=True)
    wm = projected_wannier(PBEU_RUN, tm="Ni", with_oxygen=True)
    cb = cluster_one_body(wm, 0)
    h_u = np.array(cb.h_d)
    om_u, sp_u, _cut = aci_spectrum(h_u)
    print(f"10Dq PBE   = {cf_summary(h_pbe)['tenDq_eV']:+.3f} eV")
    print(f"10Dq PBE+U = {cf_summary(h_u)['tenDq_eV']:+.3f} eV   optical anchor {OPTICAL_10DQ_EV} eV")
    np.savez(OUT / "atomx_FP-AciU_NiO.npz", omega=om_u, mu=sp_u,
             meta='{"model": "FP-AciU", "note": "PBE+U(U_lr=6.073) reprojected h_d"}')
    exps = [e for e in EXPERIMENTS if e["compound"] == "NiO"]
    for e in exps:
        w = WINDOWS["NiO"]
        E_raw, mu_raw = e["loader"]()
        scan = extract(E_raw, mu_raw, w, label=e["label"], source=e["source"])
        E_x, mu_x = np.array(scan["energy_eV"]), np.array(scan["mu"])
        line = {}
        for tag, (om, sp) in (("PBE", (om_pbe, sp_pbe)), ("PBE+U", (om_u, sp_u))):
            res = score_against(E_x, mu_x, om + ATOMX_L3_REF["NiO"], sp, w)
            grid, a, b = res["_curves"]
            l3m = (grid >= w["l3"][0]) & (grid <= w["l3"][1])
            l3_pk = float(grid[l3m][np.argmax(a[l3m])])
            sat = (l3_pk + 5.0, w["split"] - 1.0)
            line[tag] = (res, grid, a, b, sat)
        for tag, (res, grid, a, b, sat) in line.items():
            print(f"  {e['label']:<22s} {tag:<6s} r_all={res['pearson_r']:.3f} "
                  f"r_L3={region_r(grid, a, b, *w['l3']):.3f} "
                  f"r_sat={region_r(grid, a, b, *sat):.3f} "
                  f"r_L2={region_r(grid, a, b, *w['l2']):.3f} "
                  f"br_err={res['branching_th'] - res['branching_exp']:+.3f}")


if __name__ == "__main__":
    main()
