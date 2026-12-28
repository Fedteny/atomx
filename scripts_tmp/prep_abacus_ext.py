#!/usr/bin/env python3
"""Prepare ABACUS SCF inputs for the 10-material comparison extension.

lepidocrocite: COD 9017382 (Christensen 1982, Cmc21, with H).
metallic iron: bcc a=2.8665 (same entry as fp_xas_feff_baseline.STRUCTURES).
iron_sulfate is ABACUS-blocked (no S numerical orbital in PP_ORB) -- FEFF/OCEAN only.

Run with the xas conda env.  Writes /data/runs/abacus_l23/{lepidocrocite,metallic_iron}/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fp_xas_abacus as A  # noqa: E402
import numpy as np  # noqa: E402
from fp_xas_feff_baseline import STRUCTURES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "lepidocrocite": (STRUCTURES["lepidocrocite"][1], (6, 2, 6)),
    "metallic_iron": (STRUCTURES["metallic_iron"][1], (8, 8, 8)),
}

for name, (s, kmesh) in CASES.items():
    d = A.RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    nel = sum(A.valence(x.specie.symbol) for x in s)
    nbands = int(np.ceil(nel / 2 * 1.4))
    (d / "STRU").write_text(A.stru_text(s))
    (d / "INPUT").write_text(A.input_text(name, nbands))
    (d / "KPT").write_text(f"K_POINTS\n0\nGamma\n{kmesh[0]} {kmesh[1]} {kmesh[2]} 0 0 0\n")
    print(name, s.composition.reduced_formula, len(s), "atoms", nel, "electrons", nbands, "bands")
    for el in ("Fe",):
        sites = [x for x in s if x.specie.symbol == el]
        if sites:
            ds = sorted(float(n.nn_distance) for n in s.get_neighbors(sites[0], 3.2))
            print("  Fe-O nn:", [round(x, 3) for x in ds[:6]])
