#!/usr/bin/env python3
"""Fayalite Fe2SiO4 L2,3 FP-A / FP-A80 / FP-Aci spectra: two-site (M1/M2) d-only ligand-field sum.

Same recipe as fp_xas_atomx.lfm_spectrum (d-only projected-Wannier crystal field from the ABACUS
PBE run, Dirac-Fock Fe2+ 3d6 integrals from atomic_integrals.json), but fayalite has two
crystallographically distinct Fe2+ sites in 1:1 ratio (M1 = 4a, M2 = 4c, Fujino 1981).  Each site
gets its own h_d and d-density matrix in a COMMON energy zero (only the two-site average trace is
removed -- the M1/M2 centroid offset is kept), the per-site l23_spectrum results are summed with
equal weight, and the L3/L2 cut is placed on the sum exactly as in fp_xas_atomx._spectrum.

FP-Aci kappa: S5-EOL CI of Fe II 3d6 (scripts/fp_xas_kappa_ci_ions.py -> kappa_ci_ions.json,
"Fe II" kappa_eff), applied to d-d and p-d multipoles alike (same convention as the other ions,
which lack a p-d CI).  FP-A80 = 0.80, FP-A = 1 (bare DF).

Usage: PYTHONPATH=src python scripts/fp_xas_fayalite.py
Outputs: output/fp_xas/atomx_{FP-A,FP-A80,FP-Aci}_fayalite.npz  (omega, mu, meta)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp_xas_atomx as F  # noqa: E402
import numpy as np  # noqa: E402

from atomx.embedding import charge_transfer_multiplet as ai  # noqa: E402
from atomx.embedding.wannier_l23 import (  # noqa: E402
    cf_summary,
    cluster_one_body,
    d_density_matrix,
    projected_wannier,
)

OUT = F.OUT
RUN = "/data/runs/abacus_l23/fayalite"
GAMMA_L3, GAMMA_L2 = F.GAMMA_L3, F.GAMMA_L2
N_D = 6


def site_reps(wm):
    """One representative atom index per distinct Fe site, identified by fractional y."""
    fe = sorted({a for a, _, t, _ in wm.labels if t == "d"})
    lat = wm.lattice
    groups = {}
    for a in fe:
        y = (wm.positions[[i for i, (b, _, t, _) in enumerate(wm.labels) if b == a and t == "d"][0]]
             @ np.linalg.inv(lat))[1] % 1.0
        key = "M1" if min(abs(y - 0.0), abs(y - 0.5), abs(y - 1.0)) < 0.1 else "M2"
        groups.setdefault(key, a)
    return groups


def kappa_ci() -> float:
    return float(json.loads((OUT / "kappa_ci_ions.json").read_text())["Fe II"]["kappa_eff"])


def sum_spectrum(n_d, bis, bfs, zeta_p):
    """fp_xas_atomx._spectrum convention applied to the equal-weight sum of per-site spectra."""
    om = np.arange(-150.0, 150.0, 0.05)
    sp = np.zeros_like(om)
    for bi, bf in zip(bis, bfs, strict=True):
        sp += ai.l23_spectrum(n_d, bi, bf, with_ligands=False, omega_eV=om,
                              gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L3, l3_l2_split_eV=1e9).spectrum
    onset = float(om[np.argmax(sp >= 0.05 * sp.max())])
    om = np.arange(onset - 8.0, onset + 1.5 * zeta_p + 25.0, 0.02)
    sp = np.zeros_like(om)
    for bi, bf in zip(bis, bfs, strict=True):
        sp += ai.l23_spectrum(n_d, bi, bf, with_ligands=False, omega_eV=om,
                              gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L3, l3_l2_split_eV=1e9).spectrum
    cut = F.split_point(om, sp, onset, zeta_p)
    res = ai.l23_spectrum(n_d, bis[0], bfs[0], with_ligands=False, omega_eV=om,
                          gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2, l3_l2_split_eV=cut)
    tot = res.spectrum.copy()
    for bi, bf in zip(bis[1:], bfs[1:], strict=True):
        tot += ai.l23_spectrum(n_d, bi, bf, with_ligands=False, omega_eV=om,
                               gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2, l3_l2_split_eV=cut).spectrum
    res.spectrum = tot / len(bis)
    return res, cut


def build(model: str):
    kappa = {"FP-A": 1.0, "FP-A80": 0.8}.get(model, kappa_ci())
    cache = OUT / f"atomx_{model}_fayalite.npz"
    if cache.exists():
        print(model, "cached", cache)
        return
    wm = projected_wannier(RUN, tm="Fe", with_oxygen=False)
    reps = site_reps(wm)
    print(f"{model}: kappa={kappa:.4f}  sites {reps}  min_singular={wm.min_singular:.4f}", flush=True)
    ini, fin = F.ion_integrals("Fe2+")
    hs, rhos = {}, {}
    for tag, a in reps.items():
        c = cluster_one_body(wm, a)
        hs[tag] = c.h_d
        rhos[tag] = d_density_matrix(wm, a, N_D)
        print(f"  {tag}: 10Dq={cf_summary(c.h_d)['tenDq_eV']:+.3f} eV  centroid={np.trace(c.h_d).real / 5:.3f} eV",
              flush=True)
    # aspherical double counting (same as FP-A*aDC): subtract the multipole mean field of the
    # site's own DFT d density from its h_d.
    if model.endswith("aDC"):
        for tag in hs:
            hs[tag] = hs[tag] - ai.multipole_mean_field(rhos[tag], kappa * ini.F2dd, kappa * ini.F4dd)
    c0 = float(np.mean([np.trace(h).real / 5 for h in hs.values()]))     # common zero, keep M1/M2 offset
    bis, bfs = [], []
    for tag in reps:
        h_d = hs[tag] - c0 * np.eye(5)
        bis.append(ai.block_from_integrals(ini, h_d, kappa=kappa))
        bfs.append(ai.block_from_integrals(fin, h_d, kappa=kappa))
    t = time.time()
    res, cut = sum_spectrum(N_D, bis, bfs, fin.zeta_p)
    meta = dict(model=model, kappa=kappa, sites={k: int(v) for k, v in reps.items()},
                dims=list(res.dims), l3_l2_cut_rel_eV=cut, n_ground_states=len(res.ground_weights),
                sum_rule=float(res.sum_rule), wall_s=round(time.time() - t, 1))
    np.savez(cache, omega=res.omega_eV, mu=res.spectrum, meta=json.dumps(meta, default=float))
    print(f"  wrote {cache}  ({meta['wall_s']} s)")


if __name__ == "__main__":
    for m in (sys.argv[1:] or ["FP-A", "FP-A80", "FP-Aci"]):
        build(m)
