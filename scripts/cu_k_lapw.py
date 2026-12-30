"""Generate and validate scalar exciting Cu crystal fields in atomic units."""

import argparse
import hashlib
import itertools
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from atomx.constants import BOHR_RADIUS_M

A = 3.615 / (BOHR_RADIUS_M * 1e10)
RMT = 2.4


def cell(count):
    """Oh cells with one inequivalent absorber. Rows are Cartesian vectors / a."""
    box = {
        1: (np.ones((3, 3)) - np.eye(3)) / 2,
        8: np.ones((3, 3)) - np.eye(3),
        16: np.ones((3, 3)) - 2 * np.eye(3),
        32: np.eye(3) * 2,
    }[count]
    sites = {}
    for p in itertools.product(range(-4, 5), repeat=3):
        if sum(p) % 2:
            continue
        frac = tuple(np.mod(np.array(p) @ np.linalg.inv(box) / 2, 1).round(10))
        sites[frac] = min(sites.get(frac, np.inf), sum(x * x for x in p))
    if len(sites) != count:
        raise ArithmeticError("wrong atom count")
    xyz = sorted(sites, key=sites.get)
    return box, np.array(xyz), np.array([sites[p] for p in xyz])


def write_input(path, species, count):
    box, xyz, shell = cell(count)
    data = ET.Element("input")
    ET.SubElement(data, "title").text = "Cu K core screening"
    structure = ET.SubElement(data, "structure", speciespath=".")
    lattice = ET.SubElement(structure, "crystal", scale=str(A))
    for row in box:
        ET.SubElement(lattice, "basevect").text = " ".join(map(str, row))
    for hole in [True, False] if count > 1 else [False]:
        sp = ET.parse(species)
        sp.find(".//muffinTin").set("radius", str(RMT))
        for n in (1, 4):
            state = sp.find(f".//atomicState[@n='{n}'][@l='0']")
            if float(state.get("occ")) != (2 if n == 1 else 1) or (
                state.get("core") != ("true" if n == 1 else "false")
            ):
                raise ValueError("expected Cu 1s² core 4s¹ valence")
            if hole:
                state.set("occ", str(1 if n == 1 else 2))
        name = "CuK.xml" if hole else "Cu.xml"
        sp.write(path / name, xml_declaration=True, encoding="UTF-8")
        group = ET.SubElement(structure, "species", speciesfile=name)
        for r in xyz[((shell == 0) & (count > 1)) == hole]:
            ET.SubElement(group, "atom", coord=" ".join(map(str, r)))
    ET.SubElement(
        data,
        "groundstate",
        xctype="GGA_PBE",
        ngridk="8 8 8" if count == 1 else "4 4 4",
        rgkmax="7",
        nempty="20",
        swidth="0.01",
        stype="Gaussian",
        scfconv="multiple",
        epsengy="1d-7",
        epspot="1d-6",
        epschg="1d-6",
        outputlevel="high",
    )
    ET.indent(data)
    ET.ElementTree(data).write(path / "input.xml")


def run(path, species, exe, count):
    path.mkdir()
    write_input(path, species, count)
    with (path / "run.log").open("w") as log:
        subprocess.run(
            [str(exe.resolve())],
            cwd=path,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if "Convergence targets achieved" not in (path / "INFO.OUT").read_text():
        raise ArithmeticError(f"SCF failed in {path}")
    (path / "source.json").write_text(
        json.dumps(
            {
                str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    exe,
                    exe.with_name("libexcitingLib.so"),
                    species,
                    Path(__file__),
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("count", type=int, choices=[1, 8, 16, 32])
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument(
        "--species",
        type=Path,
        default=Path.home() / "code/exciting/exciting/species/Cu.xml",
    )
    opt = ap.parse_args()
    run(opt.root / str(opt.count), opt.species, opt.exe, opt.count)
