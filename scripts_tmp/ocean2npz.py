"""Convert OCEAN CNBSE absspct_*_2p_* files to ocean_<case>.npz (E_eV, mu).

Recipe (reverse-engineered from the archived scoreboard npz, reproduced with
r = 1.0): mu = sum of ``Spect`` (col 1) over all (site, polarization)
channels; ``E = col0 + offset`` with col0 used NUMERICALLY as eV (the frozen
scoreboard's existing OCEAN baseline uses this convention; the scorer is
onset-anchored with a corr-max rigid shift, so a constant offset within a few
eV is immaterial).  Offset = the compound's reference L3 energy.

The absolute photon-energy scale of OCEAN's absspct grid is NOT used; this is
the same convention as the four archived ocean_*.npz already on the
scoreboard, which keeps old and new OCEAN rows directly comparable.
"""
import sys
from pathlib import Path

import numpy as np

RUNS = Path("/data/runs/ocean")
OUT = Path("/data/code/atomx/output/fp_xas")
ANCHOR = {"rutile-TiO2": 460.0, "a-Fe2O3": 709.5, "NiO": 854.0, "CuO": 931.5,
          "fayalite": 707.5, "lepidocrocite": 709.5, "iron_sulfate": 709.5,
          "metallic_iron": 707.0, "Cu2O": 932.5, "Cu metal": 932.7}


DIR2CASE = {"Cu_metal": "Cu metal"}   # OCEAN run dir -> compound key


def convert(case: str) -> Path:
    files = sorted((RUNS / case / "CNBSE").glob("absspct_*_2p_*"))
    if not files:
        raise FileNotFoundError(f"no absspct files for {case}")
    e_ref, mu = None, None
    for f in files:
        d = np.loadtxt(f, skiprows=2)
        if e_ref is None:
            e_ref, mu = d[:, 0].copy(), d[:, 1].copy()
        else:
            mu = mu + d[:, 1]
    compound = DIR2CASE.get(case, case)
    path = OUT / f"ocean_{case}.npz"
    np.savez(path, E=e_ref + ANCHOR[compound], mu=mu)
    print(f"{case}: {len(files)} channels, {len(e_ref)} pts -> {path}")
    return path


if __name__ == "__main__":
    for c in sys.argv[1:]:
        convert(c)
