#!/usr/bin/env python3
"""d10 L-edge spectra for the Cu2O / Cu metal hold-out scans (zero-parameter extension).

The closed-3d-shell channel 2p -> 4s has no internal multiplet structure (p-s exchange
is spin-only), so the model spectrum is the Dirac-Fock doublet
    E(L3) = edge + delta_4s - zeta/2,   E(L2) = E(L3) + 1.5 zeta,   strengths 2:1
with ``edge`` and ``zeta`` from a fully relaxed Cu+ DF solve (Delta-SCF edge;
jj-pinned Delta-SCF splitting with Breit, the same recipe the d8/d9 CI path uses)
and the solid entering only through delta_4s = mean Cu-4s on-site diagonal of the
ABACUS PBE H(R) minus the DF 4s orbital energy (the s analogue of the crystal field).

Absolute-energy anchor: the npz omega grid has the L3 line at 0, so the crosscheck
scorer's ATOMX_L3_REF (Cu2O 932.5, Cu metal 932.7) places it absolutely.  The step
term is off by default -- there is no d-electron count left to normalise it against.

Usage: PYTHONPATH=src python scripts/fp_xas_d10.py [case ...]
Outputs: output/fp_xas/atomx_FP-Aci_{case}.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp_xas_atomx as F  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE.parent / "src"))
from atomx.embedding.d10_spectra import (  # noqa: E402
    d10_l23_spectrum,
    dirac_fock_d10,
    onsite_4s,
)

RUNS = Path("/data/runs/abacus_l23")
CASES = {
    "Cu2O": dict(Z=29, run=RUNS / "Cu2O"),
    "Cu metal": dict(Z=29, run=RUNS / "Cu metal"),
}


def build(case: str) -> None:
    c = CASES[case]
    cache = F.OUT / f"atomx_FP-Aci_{case}.npz"
    if cache.exists():
        print(case, "cached", cache)
        return
    a = dirac_fock_d10(c["Z"])
    eps4s = onsite_4s(c["run"])
    delta = eps4s - a.eps_4s_df_eV
    om = np.arange(-8.0, 1.5 * a.zeta_h_eV + 25.0, 0.02)
    mu = d10_l23_spectrum(a, delta, om, gamma_l3_eV=F.GAMMA_L3, gamma_l2_eV=F.GAMMA_L2)
    meta = dict(model="FP-Aci", channel="2p->4s d10", Z=a.Z, charge=a.charge,
                edge_df_eV=a.edge_eV, zeta_h_eV=a.zeta_h_eV, l3_l2_splitting_eV=1.5 * a.zeta_h_eV,
                r_ps_a0=a.r_ps_a0, eps_4s_df_eV=a.eps_4s_df_eV,
                eps_4s_pbe_eV=eps4s, delta_4s_eV=delta)
    np.savez(cache, omega=om, mu=mu, meta=json.dumps(meta, default=float))
    print(f"{case}: edge(DF)={a.edge_eV:.2f} zeta={a.zeta_h_eV:.3f} (split {1.5 * a.zeta_h_eV:.3f}) "
          f"eps4s DF={a.eps_4s_df_eV:.3f} PBE={eps4s:.3f} delta={delta:+.3f}")
    print(f"  wrote {cache}")


if __name__ == "__main__":
    for case in (sys.argv[1:] or list(CASES)):
        build(case)
