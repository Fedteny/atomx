#!/usr/bin/env python3
"""Generate OCEAN inputs for the 10-material comparison extension.

Six new runs: fayalite, lepidocrocite, metallic_iron, iron_sulfate, Cu2O, Cu metal.
Conventions copied from the working fe2o3/cuo templates (/data/runs/ocean/*): rprim in Bohr
with acell {1 1 1}, ONCVPSP-PBE-PDv0.4-stringent database (PPs generated locally by the
bundled ocean-branch oncvpsp.x), scfac 0.80, cnbse.broaden 0.2, occopt 3.

Run with the xas conda env (pymatgen).  Writes /data/runs/ocean/<case>/<case>.in.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fp_xas_feff_baseline import STRUCTURES  # noqa: E402

BOHR = 1.8897261254578281
RUNS = Path("/data/runs/ocean")
Z = {"Ti": 22, "Fe": 26, "Ni": 28, "Cu": 29, "O": 8, "Si": 14, "S": 16, "H": 1}

# name -> (k mesh final, nbands, screen nbands, diemac, metal)
CASES = {
    "fayalite":        ((2, 2, 2), 220, 320, 6.0, False),
    "lepidocrocite":   ((2, 4, 2), 130, 200, 6.0, False),
    "metallic_iron":   ((6, 6, 6), 40, 80, 1000.0, True),
    "iron_sulfate":    ((2, 2, 2), 300, 400, 6.0, False),
    "Cu2O":            ((4, 4, 4), 70, 130, 7.0, False),
    "Cu metal":        ((6, 6, 6), 40, 80, 1000.0, True),
}

for name, (nk, nbands, snbands, diemac, _metal) in CASES.items():
    metal_el, s = STRUCTURES[name]
    sites = sorted(s, key=lambda x: 0 if x.specie.symbol == metal_el else 1)  # absorber first (cuo.in convention)
    species = [metal_el] + sorted({x.specie.symbol for x in s} - {metal_el})
    lat = s.lattice.matrix * BOHR
    lines = [
        f"# {name} ({s.composition.reduced_formula}), PBE nspin 1 -- atomx 10-material comparison",
        "para_prefix{ mpirun -n 8 }", "dft qe", "pp_database ONCVPSP-PBE-PDv0.4-stringent",
        "ecut 90", f"nkpt {{ {nk[0]} {nk[1]} {nk[2]} }}", f"ngkpt {{ {nk[0]} {nk[1]} {nk[2]} }}",
        f"nbands {nbands}", "screen.nkpt{ 2 2 2 }", f"screen.nbands {snbands}",
        "cnbse.xmesh{ 8 8 8 }", "acell { 1.0 1.0 1.0 }", "rprim {",
        *[f"  {v[0]:12.8f} {v[1]:12.8f} {v[2]:12.8f}" for v in lat],
        "}", f"ntypat {len(species)}", "znucl { " + " ".join(str(Z[e]) for e in species) + " }",
        "typat { " + " ".join(str(species.index(x.specie.symbol) + 1) for x in sites) + " }",
        "xred {",
        *[f"  {x.frac_coords[0]:10.8f} {x.frac_coords[1]:10.8f} {x.frac_coords[2]:10.8f}" for x in sites],
        "}", f"diemac {diemac}", "edges{ 1 2 1 }", "screen.shells{ 4.0 }", "cnbse.rad{ 4.0 }",
        "scfac 0.80", "cnbse.broaden 0.2", "screen.grid.shells { -1 6 }", "screen.grid.rmax 10",
        "occopt 3", "degauss 0.002", "dft.mixing 0.3", "",
    ]
    d = RUNS / name.replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name.replace(' ', '_')}.in").write_text("\n".join(lines))
    print(name, len(s), "atoms", species)
