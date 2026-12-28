#!/usr/bin/env python3
"""Prepare fayalite Fe2SiO4 (Pnma) ABACUS SCF inputs for the L2,3 ligand-field pipeline.

Structure: COD 1000064, Fujino, Sasaki, Takeuchi & Sadanaga 1981 (Acta Cryst.
B37, 513) ambient fayalite electron-density study; CIF stored at
data/structures/fayalite_Fujino1981_cod1000064.cif (Pbnm as published; pymatgen
expands the symmetry).  Same output convention as scripts/fp_xas_abacus.py
(literature-lattice lineage for the other oxides); primitive cell = 28-atom cell.

Run with the xas conda env (pymatgen).  Writes /data/runs/abacus_l23/fayalite/{STRU,INPUT,KPT}.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fp_xas_abacus as A  # noqa: E402
import numpy as np  # noqa: E402
from pymatgen.core import Structure  # noqa: E402

FAYALITE = Structure.from_file(str(Path(__file__).resolve().parents[1]
                                     / "data/structures/fayalite_Fujino1981_cod1000064.cif"))

d = A.RUNS / "fayalite"
d.mkdir(parents=True, exist_ok=True)
nel = sum(A.valence(s.specie.symbol) for s in FAYALITE)
nbands = int(np.ceil(nel / 2 * 1.4))
(d / "STRU").write_text(A.stru_text(FAYALITE))
(d / "INPUT").write_text(A.input_text("fayalite", nbands))
(d / "KPT").write_text("K_POINTS\n0\nGamma\n4 2 4 0 0 0\n")
print("fayalite", FAYALITE.composition.reduced_formula, len(FAYALITE), "atoms", nel, "electrons", nbands, "bands")
fe = [s for s in FAYALITE if s.specie.symbol == "Fe"]
print("Fe sites:", [tuple(round(float(x), 4) for x in s.frac_coords) for s in fe])
for s in fe:
    ds = sorted(float(n.nn_distance) for n in FAYALITE.get_neighbors(s, 3.2))
    print("  Fe-O nn:", [round(x, 3) for x in ds[:6]])
print("wrote", d)
