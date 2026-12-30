"""All-electron Cu 2p fractional core holes. Each edge has its own SCF."""

import argparse
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from atomx.embedding.band_optics import EV_PER_HA

INPUT = """<input>
  <title>Cu fcc L-edge constrained occupations</title>
  <structure speciespath=".">
    <crystal scale="6.831359940429">
      <basevect>0.0 0.5 0.5</basevect>
      <basevect>0.5 0.0 0.5</basevect>
      <basevect>0.5 0.5 0.0</basevect>
    </crystal>
    <species speciesfile="Cu.xml"><atom coord="0.0 0.0 0.0"/></species>
  </structure>
  <groundstate xctype="GGA_PBE" ngridk="8 8 8" rgkmax="7" nempty="20"
    swidth="0.01" stype="Gaussian" scfconv="multiple" epsengy="1d-7"
    epspot="1d-6" epschg="1d-6" outputlevel="high" />
</input>
"""


def run(exe, species, root):
    root.mkdir()
    records = {}
    paths = [
        Path(__file__),
        exe,
        exe.with_name("libexcitingLib.so"),
        species,
        Path(__file__).resolve().parents[1]
        / "docs/exciting_2026_12_30/phase2/export_cu.py",
    ]
    for edge, kappa in (("ground", 0), ("L3", 2), ("L2", 1)):
        dr = root / edge
        dr.mkdir()
        (dr / "ax_export_cu").touch()
        sp = ET.parse(species)
        holes = 0 if not kappa else 1 / 32
        state = sp.findall(".//atomicState[@n='2'][@l='1']")
        if len(state) != 2 or any(
            x.get("core") != "true" or float(x.get("occ")) != 2 * int(x.get("kappa"))
            for x in state
        ):
            raise ValueError("expected frozen full Cu 2p core")
        for x in state:
            if int(x.get("kappa")) == kappa:
                x.set("occ", str(2 * kappa - holes))
        sp.write(dr / "Cu.xml", encoding="UTF-8", xml_declaration=True)
        (dr / "input.xml").write_text(INPUT)
        with (dr / "run.log").open("w") as log:
            subprocess.run(
                [str(exe)],
                cwd=dr,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=480,
            )
        if "Convergence targets achieved" not in (dr / "INFO.OUT").read_text():
            raise ValueError(f"SCF failed in {dr}")
        waves = sorted(dr.glob("ax_cu_*"))
        if len(waves) != 29:
            raise ValueError(
                "requires the instrumented serial build and 29 irreducible k points"
            )
        paths.extend(waves)
        step = ET.parse(dr / "info.xml").findall(".//iter")[-1]
        charges = step.find("charges")
        q = [float(charges.get(name)) for name in ("totalcharge", "core", "valence")]
        np.testing.assert_allclose(q, [29 - holes, 12 - holes, 17], atol=1e-6, rtol=0)
        residuals = {
            name: abs(float(step.get(name))) for name in ("rms", "deltae", "chgdst")
        }
        if any(
            residuals[name] > tol
            for name, tol in zip(residuals, [1e-6, 1e-7, 1e-6], strict=True)
        ):
            raise ValueError(f"final residuals {residuals}")
        ef = float(step.find("energies").get("fermiEnergy"))
        levels = ET.parse(dr / "evalcore.xml").findall(".//state[@n='2'][@l='1']")
        binding = {
            x.get("k"): (ef - float(x.get("eigenvalue"))) * EV_PER_HA for x in levels
        }
        if set(binding) != {"1", "2"}:
            raise ValueError("missing spin-orbit partners")
        records[edge] = dict(
            iterations=int(step.get("iteration")),
            charges=q,
            occupations={x.get("kappa"): float(x.get("occ")) for x in state},
            residuals=residuals,
            fermi_Ha=ef,
            EF_minus_core_eV=binding,
        )
        print(edge, records[edge], flush=True)
        paths.extend(
            dr / name
            for name in (
                "Cu.xml",
                "input.xml",
                "INFO.OUT",
                "info.xml",
                "evalcore.xml",
                "eigval.xml",
            )
        )
    records["sha256"] = {
        str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths
    }
    (root / "summary.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--species",
        type=Path,
        default=Path.home() / "code/exciting/exciting/species/Cu.xml",
    )
    args = p.parse_args()
    run(args.exe.resolve(), args.species, args.root)
