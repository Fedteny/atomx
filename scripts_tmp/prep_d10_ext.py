#!/usr/bin/env python3
"""Prep + run ABACUS PBE ground states for the d10 extension: Cu2O (cuprite) and Cu metal.

Reuses fp_xas_abacus.py machinery (stru_text/input_text/FILES); adds the two
d10 targets with k-meshes appropriate to their metallicity.  Cu metal is a
good metal: 10x10x10 Gamma + gaussian smearing 0.01 Ry (fp_xas_abacus defaults).
Outputs: /data/runs/abacus_l23/<name>/{STRU,INPUT,KPT,OUT.*}
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fp_xas_feff_baseline import STRUCTURES  # noqa: E402
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer  # noqa: E402

from fp_xas_abacus import ABACUS, KMESH, MPIRUN, RUNS, input_text, stru_text, valence  # noqa: E402

KMESH["Cu2O"] = (8, 8, 8)
KMESH["Cu metal"] = (10, 10, 10)


def main():
    for name in ("Cu2O", "Cu metal"):
        _metal, conv = STRUCTURES[name]
        s = SpacegroupAnalyzer(conv, symprec=1e-3).get_primitive_standard_structure()
        d = RUNS / name
        d.mkdir(parents=True, exist_ok=True)
        nel = sum(valence(site.specie.symbol) for site in s)
        nbands = int(np.ceil(nel / 2 * 1.4)) + 4  # d10 metal/semiconductor: extra unoccupied headroom
        (d / "STRU").write_text(stru_text(s))
        (d / "INPUT").write_text(input_text(name, nbands))
        k = KMESH[name]
        (d / "KPT").write_text(f"K_POINTS\n0\nGamma\n{k[0]} {k[1]} {k[2]} 0 0 0\n")
        print(name, s.composition.reduced_formula, len(s), "atoms", nel, "electrons", nbands, "bands")
        if not (d / f"OUT.{name}" / "data-HR-sparse_SPIN0.csr").exists():
            env = dict(os.environ, OMP_NUM_THREADS="2")
            with open(d / "run.log", "w") as log:
                subprocess.run([MPIRUN, "-np", "8", ABACUS], cwd=d, stdout=log, stderr=subprocess.STDOUT,
                               env=env, check=False)
        print("   done:", (d / f"OUT.{name}" / "data-HR-sparse_SPIN0.csr").exists())


if __name__ == "__main__":
    main()
