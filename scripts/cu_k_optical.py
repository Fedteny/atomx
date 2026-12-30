"""Ab initio Cu optical loss including intraband carriers from LAPW velocities."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

from scripts.cu_k_fields import digest
from scripts.cu_k_lapw import A, write_input


def optical_moments(w, elf, epsilon):
    if (
        not np.isfinite([w, elf, epsilon]).all()
        or not np.all(np.diff(w) > 0)
        or w[0] != 0
        or np.any(elf < 0)
        or elf[0] != 0
    ):
        raise ValueError("expected passive Cu loss including zero")
    np.testing.assert_allclose(elf, -(1 / epsilon).imag, rtol=2e-8, atol=1e-10)
    integrand = np.r_[elf[1] / w[1], elf[1:] / w[1:]]
    static = 2 / np.pi * simpson(integrand, x=w)
    effective = 2 / np.pi * simpson(w * elf, x=w) * (A**3 / 4) / (4 * np.pi)
    if abs(static - 1) >= 0.03:
        raise ArithmeticError(f"metallic inverse sum {static}")
    return dict(inverse_sum=static, effective_electrons=effective)


def optical(folder, species, exe, mesh):
    folder.mkdir()
    write_input(folder, species, 1)
    inp = ET.parse(folder / "input.xml")
    gs = inp.find("groundstate")
    gs.set("ngridk", " ".join([str(mesh)] * 3))
    gs.set("nempty", "32")
    gs.set("rgkmax", "8")
    props = ET.SubElement(inp.getroot(), "properties")
    ET.SubElement(props, "momentummatrix")
    diel = ET.SubElement(
        props,
        "dielmat",
        intraband="true",
        wmax="6",
        wgrid="2401",
        swidth="0.01",
        tevout="false",
    )
    ET.SubElement(diel, "epscomp").text = "3 3"
    ET.indent(inp)
    inp.write(folder / "input.xml")
    with (folder / "run.log").open("w") as log:
        subprocess.run(
            [str(exe.resolve())],
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if "Convergence targets achieved" not in (folder / "INFO.OUT").read_text():
        raise ArithmeticError("no optical SCF convergence marker")
    step = ET.parse(folder / "info.xml").findall(".//iter")[-1]
    if not np.all(
        np.array([abs(float(step.get(x))) for x in ("rms", "deltae", "chgdst")])
        <= [1e-6, 1e-7, 1e-6]
    ):
        raise ArithmeticError("optical SCF final residuals")
    w, elf = np.loadtxt(folder / "LOSS_33.OUT").T
    ew, re, im = np.loadtxt(folder / "EPSILON_33.OUT").T
    np.testing.assert_array_equal(w, ew)
    eps = re + 1j * im
    info = optical_moments(w, elf, eps)
    info["mesh"] = mesh
    info["plasma_Ha"] = float((folder / "PLASMA_33.OUT").read_text().split()[0])
    info["sha256"] = {
        p.name: digest(p)
        for p in [
            exe,
            exe.with_name("libexcitingLib.so"),
            Path(__file__),
            *[
                folder / x
                for x in [
                    "input.xml",
                    "Cu.xml",
                    "STATE.OUT",
                    "PMAT.OUT",
                    "PLASMA_33.OUT",
                    "EPSILON_33.OUT",
                    "LOSS_33.OUT",
                    "info.xml",
                ]
            ],
        ]
    }
    np.savez_compressed(
        folder / "elf.npz",
        energy=w,
        elf=elf,
        eps=eps,
        metadata=json.dumps(info, allow_nan=False),
    )
    print(info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--mesh", type=int, required=True, choices=[12, 16])
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument(
        "--species",
        type=Path,
        default=Path.home() / "code/exciting/exciting/species/Cu.xml",
    )
    opt = ap.parse_args()
    optical(opt.folder, opt.species, opt.exe, opt.mesh)
