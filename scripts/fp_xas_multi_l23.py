#!/usr/bin/env python3
"""Multi-material atomx L2,3 spectra for the 10-material comparison: per-inequivalent-site
d-only ligand-field sum (same recipe as scripts/fp_xas_fayalite.py).

Distinct Fe/TM sites are detected by their local coordination fingerprint (sorted nearest-
neighbour distances), so any number of crystallographic sites is handled; each site gets its
own h_d / d density in a common energy zero (only the average trace is removed), spectra are
summed with equal weight, and the L3/L2 cut is placed on the sum (fp_xas_atomx._spectrum
convention).

CASES registry: (run dir, ion key in atomic_integrals.json, n_d, kappa, model tag).
  lepidocrocite  Fe3+ d5, kappa = Fe IV S5-EOL CI (0.9036)
  metallic_iron  Fe+ 3d7 proxy for bcc Fe (no CI kappa; FP-A80).  NOTE: itinerant
                 metal -- the d-only cluster model is a stretch; reported with caveat.

Usage: PYTHONPATH=src python scripts/fp_xas_multi_l23.py [case ...]
Outputs: output/fp_xas/atomx_{model}_{case}.npz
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
    projected_wannier,
)

OUT = F.OUT
KAPPA_CI = json.loads((OUT / "kappa_ci_ions.json").read_text())
CASES = {
    "lepidocrocite": dict(run="/data/runs/abacus_l23/lepidocrocite", tm="Fe", ion="Fe3+", n_d=5,
                          kappa=float(KAPPA_CI["Fe IV"]["kappa_eff"]), model="FP-Aci"),
    "iron_sulfate": dict(run="/data/runs/abacus_l23/iron_sulfate", tm="Fe", ion="Fe3+", n_d=5,
                         kappa=float(KAPPA_CI["Fe IV"]["kappa_eff"]), model="FP-Aci"),
    "LiCoO2": dict(run="/data/runs/abacus_l23/LiCoO2", tm="Co", ion="Co3+", n_d=6,
                   kappa=float(KAPPA_CI["Co IV"]["kappa_eff"]), model="FP-Aci"),
    "metallic_iron": dict(run="/data/runs/abacus_l23/metallic_iron", tm="Fe", ion="Fe1+", n_d=7,
                          kappa=0.8, model="FP-A80", free_ion=True),
    # free_ion: itinerant metal -- the d-only Wannier projection is singular (min_singular 0,
    # d bands entangled with 4s/4p across E_F) and there is no ligand bath to downfold onto.
    # Report the free-ion Fe+ 3d7 multiplet instead (h_d = 0); model-coverage caveat, not a fit.
}


def site_reps(wm, tm):
    """One representative atom index per crystallographically distinct TM site.

    Fingerprint = sorted min-image nearest-neighbour distances (all orbital sites, any
    species; for metals that reduces to TM-TM).  Atoms with identical fingerprints are
    the same site translated/rotated by symmetry.
    """
    lat = wm.lattice
    cells = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    blocks = {}
    for i, (a, e, t, _m) in enumerate(wm.labels):
        if e == tm and t == "d":
            blocks.setdefault(a, []).append(i)
    reps, fps = [], []
    for a, idx in blocks.items():
        r0 = wm.positions[idx[0]]
        ds = []
        for j in range(len(wm.labels)):
            if j in idx:
                continue
            d = min(np.linalg.norm(wm.positions[j] + R @ lat - r0) for R in cells)
            if d < 3.4:
                ds.append(round(float(d), 2))
        fp = tuple(sorted(ds)[:8])
        if not any(fp == f for f in fps):
            fps.append(fp)
            reps.append(a)
    return reps


def sum_spectrum(n_d, bis, bfs, zeta_p):
    """fp_xas_atomx._spectrum convention applied to the equal-weight sum of per-site spectra."""
    om = np.arange(-150.0, 150.0, 0.05)
    sp = np.zeros_like(om)
    for bi, bf in zip(bis, bfs, strict=True):
        sp += ai.l23_spectrum(n_d, bi, bf, with_ligands=False, omega_eV=om,
                              gamma_l3_eV=F.GAMMA_L3, gamma_l2_eV=F.GAMMA_L3, l3_l2_split_eV=1e9).spectrum
    onset = float(om[np.argmax(sp >= 0.05 * sp.max())])
    om = np.arange(onset - 8.0, onset + 1.5 * zeta_p + 25.0, 0.02)
    sp = np.zeros_like(om)
    for bi, bf in zip(bis, bfs, strict=True):
        sp += ai.l23_spectrum(n_d, bi, bf, with_ligands=False, omega_eV=om,
                              gamma_l3_eV=F.GAMMA_L3, gamma_l2_eV=F.GAMMA_L3, l3_l2_split_eV=1e9).spectrum
    cut = F.split_point(om, sp, onset, zeta_p)
    tot = np.zeros_like(om)
    for bi, bf in zip(bis, bfs, strict=True):
        tot += ai.l23_spectrum(n_d, bi, bf, with_ligands=False, omega_eV=om,
                               gamma_l3_eV=F.GAMMA_L3, gamma_l2_eV=F.GAMMA_L2,
                               l3_l2_split_eV=cut).spectrum
    return om, tot / len(bis), cut


def build(case: str):
    c = CASES[case]
    cache = OUT / f"atomx_{c['model']}_{case}.npz"
    if cache.exists():
        print(case, "cached", cache)
        return
    if c.get("free_ion"):
        print(f"{case}: {c['model']} kappa={c['kappa']:.4f} ion={c['ion']} n_d={c['n_d']} "
              f"FREE-ION (no crystal field; itinerant metal caveat)", flush=True)
        wm, reps = None, [0]
        hs = {0: np.zeros((5, 5))}
    else:
        wm = projected_wannier(c["run"], tm=c["tm"], with_oxygen=True)
        reps = site_reps(wm, c["tm"])
        hs = {}
        print(f"{case}: {c['model']} kappa={c['kappa']:.4f} ion={c['ion']} n_d={c['n_d']} "
              f"sites={reps} min_singular={wm.min_singular:.4f}", flush=True)
    ini, fin = F.ion_integrals(c["ion"])
    if wm is not None:
        for a in reps:
            cb = cluster_one_body(wm, a)
            hs[a] = cb.h_d
            print(f"  site {a}: 10Dq={cf_summary(cb.h_d)['tenDq_eV']:+.3f} eV "
                  f"centroid={np.trace(cb.h_d).real / 5:.3f} eV", flush=True)
    c0 = float(np.mean([np.trace(h).real / 5 for h in hs.values()]))
    bis, bfs = [], []
    for a in reps:
        h_d = hs[a] - c0 * np.eye(5)
        bis.append(ai.block_from_integrals(ini, h_d, kappa=c["kappa"]))
        bfs.append(ai.block_from_integrals(fin, h_d, kappa=c["kappa"]))
    t = time.time()
    om, mu, cut = sum_spectrum(c["n_d"], bis, bfs, fin.zeta_p)
    meta = dict(model=c["model"], kappa=c["kappa"], ion=c["ion"], n_d=c["n_d"],
                sites=[int(a) for a in reps], l3_l2_cut_rel_eV=cut, wall_s=round(time.time() - t, 1))
    np.savez(cache, omega=om, mu=mu, meta=json.dumps(meta, default=float))
    print(f"  wrote {cache}  ({meta['wall_s']} s)")


if __name__ == "__main__":
    for case in (sys.argv[1:] or list(CASES)):
        build(case)
