#!/usr/bin/env python3
"""NiO K pre-edge (1s -> 3d E2) production run + score against NIMS Ni K-edge scans.

Theory: FP-Aci d-side inputs (same h_d and kappa as the L-edge FP-Aci curve) in
the K-edge cluster-CI module ``atomx.embedding.kedge`` (d-only v1: 1s^2 3d^n
-> 1s^1 3d^(n+1), no ligand bath, no dipole 1s->4p channel, no continuum).

Declared gaps (not silent fallbacks):
- absolute E2 intensities need the radial <3d|r^2|1s> integral the cluster
  model does not carry; the scoring shift search absorbs the edge position,
  the Pearson r uses only the lineshape;
- the dipole 1s->4p channel and the continuum are NOT computed.  The NIMS scans
  resolve the dipole edge rise (8334 eV onward) but not the quadrupole
  pre-edge shoulder: the score below is over the 8324-8333 window and is
  expected to be dominated by edge tail + noise, not by the E2 multiplet.

Frozen scoring conventions (mirroring scripts_tmp/region_ct_models.py):
linear pre-edge background on (8305, 8318) eV subtracted, max-normalised in
the score window, theory Gaussian-broadened (FWHM 0.4 eV), one rigid shift in
+-5 eV maximising Pearson r on a 0.02 eV grid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from fp_xas_atomx import OUT, SYSTEMS, model_kappa, wannier_inputs  # noqa: E402

from atomx.embedding import charge_transfer_multiplet as ai  # noqa: E402
from atomx.embedding.kedge import kedge_spectrum, kedge_sticks  # noqa: E402

NI_K_REF = 8333.0          # Ni K absorption edge (eV)
GAMMA_K = 1.5              # K-hole lifetime broadening FWHM (eV)
FWHM_SCORE = 0.4           # instrumental Gaussian in the scorer (eV)
SCORE_WINDOW = (8324.0, 8333.0)   # quadrupole pre-edge shoulder
BG_WINDOW = (8305.0, 8318.0)
SCANS = [
    ("Ni-K_NiO_Si311_10ms_131127.txt", "NIMS MDR / Kyushu, CC-BY-NC-SA"),
    ("Ni-K_NiO_Si111_10ms_131127.txt", "NIMS MDR / Kyushu, CC-BY-NC-SA"),
    ("K_NiO_Si111_20110423.txt", "NIMS MDR / Kyushu, CC-BY-NC-SA"),
]


def gaussian(fine, y, fwhm):
    sigma = fwhm / 2.3548200450309493
    k = int(4 * sigma / (fine[1] - fine[0]))
    ker = np.exp(-0.5 * (np.arange(-k, k + 1) * (fine[1] - fine[0]) / sigma) ** 2)
    return np.convolve(y, ker / ker.sum(), mode="same")


def load_scan(pattern: str):
    hits = sorted(Path("/home/zzhang/code/hyper-xas/xas-database/nims_raw_data").glob(f"*/{pattern}"))
    if not hits:
        return None
    d = np.loadtxt(hits[0])
    return d[:, 0], d[:, 1], str(hits[0])


def preprocess(E, mu):
    ok = np.isfinite(mu)
    E, mu = E[ok], mu[ok]
    m = (BG_WINDOW[0] <= E) & (BG_WINDOW[1] >= E)
    c = np.polyfit(E[m], mu[m], 1)
    return E, mu - np.polyval(c, E)


def score_preedge(om_rel, mu_th, E_x, mu_x):
    """Rigid-shift Pearson r on the SCORE_WINDOW grid; returns (r, shift_eV)."""
    grid = np.arange(SCORE_WINDOW[0], SCORE_WINDOW[1], 0.02)
    yx = np.interp(grid, E_x, mu_x)
    yx = yx / np.max(np.abs(yx))
    fine = np.arange(om_rel[0], om_rel[-1], 0.02)
    yt_f = gaussian(fine, np.interp(fine, om_rel, mu_th), FWHM_SCORE)
    best = (-2.0, 0.0)
    for sh in np.arange(-5.0, 5.0, 0.02):
        cand = np.interp(grid, fine + sh + NI_K_REF, yt_f, left=0.0, right=0.0)
        if cand.std() == 0:
            continue
        rr = float(np.corrcoef(yx, cand)[0, 1])
        if rr > best[0]:
            best = (rr, float(sh))
    return best


def main() -> dict:
    name = "NiO"
    s = SYSTEMS[name]
    kappa = model_kappa("FP-Aci", name)
    w = wannier_inputs(name)
    h_d = w["d_h_d"]
    h_d = h_d - np.trace(h_d).real / 5 * np.eye(5)
    from fp_xas_atomx import ion_integrals

    ini, fin = ion_integrals(s["ion"])
    bi = ai.block_from_integrals(ini, h_d, kappa=kappa)
    bf = ai.block_from_integrals(fin, h_d, kappa=kappa)
    om = np.arange(-8.0, 12.0, 0.02)
    res = kedge_spectrum(s["n_d"], bi, bf, omega_eV=om, gamma_eV=GAMMA_K,
                         temperature_K=300.0, n_lanczos=200)
    e_st, a_st = kedge_sticks(s["n_d"], bi, bf, temperature_K=300.0)
    cache = OUT / f"atomx_Kpre_{name}.npz"
    meta = dict(model="FP-Aci(d-only)", kappa=kappa, n_d=s["n_d"], ion=s["ion"],
                gamma_eV=GAMMA_K, sum_rule=float(res.sum_rule),
                sticks_rel_eV=[float(x) for x in e_st], sticks_a=[float(x) for x in a_st],
                declared_gaps=["no radial E2 intensity", "no dipole 1s->4p channel",
                               "no continuum", "no ligand bath (d-only v1)"])
    np.savez(cache, omega=om, mu=res.spectrum, meta=json.dumps(meta, default=float))
    print(f"saved {cache}")

    report = {"npz": str(cache), "sum_rule": float(res.sum_rule),
              "n_sticks": len(e_st), "scans": {}}
    print(f"\nK pre-edge sticks (rel. eV, isotropic E2 strength), sum_rule={res.sum_rule:.4f}:")
    for e, a in zip(e_st, a_st, strict=True):
        print(f"  {e:+.3f}  {a:.4f}")
    print(f"\nscore window {SCORE_WINDOW} eV, bg {BG_WINDOW} eV, fwhm {FWHM_SCORE} eV, "
          f"rigid shift +-5 eV (theory omega is relative; {NI_K_REF} eV reference)")
    for pattern, lic in SCANS:
        got = load_scan(pattern)
        if got is None:
            print(f"  {pattern}: NOT FOUND")
            continue
        E, mu, path = got
        E, y = preprocess(E, mu)
        r, sh = score_preedge(om, res.spectrum, E, y)
        report["scans"][pattern] = dict(pearson_r=r, shift_eV=sh, source=lic, path=path)
        print(f"  {pattern:<34s} r={r:+.3f} shift={sh:+.2f} eV")
    (OUT / "atomx_Kpre_NiO_score.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
