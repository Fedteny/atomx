"""Nonmagnetic NiO LAPW ground state to elastic Ni K EXAFS on the frozen grid."""

import argparse
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.io import FortranFile

from atomx.constants import BOHR_RADIUS_M
from atomx.scattering import real_space
from scripts import tier2_nio_exafs as nio
from scripts.cu_k_fields import digest

BOHR = BOHR_RADIUS_M * 1e10
FROZEN = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/exafs/nio/frozen.csv"
HASH = "55ea4d7562074f6ba9577cdd11b5ac37ca7d0ee2e173feca2a7a7e80338e7d34"
PROBE = np.array([0, 57, 114])
SPECIES = {
    "Ni.xml": "58be5ef3704e784653e35b45c1bcadc9e37b1f33c457daf68e80a146bed9ce53",
    "O.xml": "fd38670cef2a1cd388b3bc13c79674c1fb27578f371c0db11ee13691088869ff",
}


def crystal(job, species, exe):
    job.mkdir()
    data = ET.Element("input")
    ET.SubElement(data, "title").text = "NiO nonmagnetic ground state"
    structure = ET.SubElement(data, "structure", speciespath=".")
    lattice = ET.SubElement(structure, "crystal", scale=str(4.17 / BOHR))
    for row in (np.ones((3, 3)) - np.eye(3)) / 2:
        ET.SubElement(lattice, "basevect").text = " ".join(map(str, row))
    for name, coord in [("Ni.xml", "0 0 0"), ("O.xml", "0.5 0.5 0.5")]:
        if digest(species / name) != SPECIES[name]:
            raise ValueError(f"unexpected species file {name}")
        shutil.copyfile(species / name, job / name)
        group = ET.SubElement(structure, "species", speciesfile=name)
        ET.SubElement(group, "atom", coord=coord)
    ET.SubElement(
        data,
        "groundstate",
        xctype="GGA_PBE",
        ngridk="8 8 8",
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
    ET.ElementTree(data).write(job / "input.xml")
    with (job / "run.log").open("w") as log:
        subprocess.run(
            [str(exe.resolve())],
            cwd=job,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def fields(job):
    """Read as in cu_k_fields, trimming species-local radial padding after reshape."""
    if "Convergence targets achieved" not in (job / "INFO.OUT").read_text():
        raise ArithmeticError("SCF convergence missing")
    steps = ET.parse(job / "info.xml").findall(".//iter")
    last = steps[-1]
    res = np.array([abs(float(last.get(s))) for s in ("rms", "deltae", "chgdst")])
    if not np.all(res <= [1e-6, 1e-7, 1e-6]):
        raise ArithmeticError("SCF residual gate")
    charge = last.find("charges")
    q = [float(charge.get(name)) for name in ("totalcharge", "core", "valence")]
    np.testing.assert_allclose(q, [36, 14, 22], atol=1e-6, rtol=0)
    ef = float(last.find("energies").get("fermiEnergy"))
    np.testing.assert_allclose(ef, np.loadtxt(job / "EFERMI.OUT"), atol=1e-8, rtol=0)
    with FortranFile(job / "STATE.OUT", "r") as f:

        def integer():
            return int(f.read_ints(np.int32).item())

        f.read_record("u1")
        if [integer(), integer()] != [0, 2]:
            raise ValueError("incorrect spin or species")
        nlm, nr = integer(), integer()
        grids = []
        for count, radius in ((350, 2.0), (250, 1.45)):
            if (integer(), integer()) != (1, count) or nr != 350:
                raise ValueError("incorrect mesh length")
            r = f.read_reals()
            if (
                len(r) != count
                or not np.all(np.isfinite(r))
                or not np.all(np.diff(r) > 0)
                or abs(r[-1] - radius) > 1e-10
            ):
                raise ValueError("incorrect mesh")
            grids.append(r)
        ngrid = np.prod(f.read_ints())
        ng = integer()
        if [integer(), integer(), integer()] != [0, 1, 0]:
            raise ValueError("unexpected spin or Hubbard U")
        integer()
        size = nlm * nr * 2

        def moments(extra=0):
            a = f.read_reals()
            if a.size != size + ngrid + extra:
                raise ValueError("invalid field record")
            mt = a[:size].reshape(2, nr, nlm)[:, :, 0] / np.sqrt(4 * np.pi)
            values = [m[: len(r)] for m, r in zip(mt, grids, strict=True)]
            if not all(np.all(np.isfinite(v)) for v in values):
                raise ValueError("nonfinite muffin-tin field")
            return values

        rho, coul, xc, v = moments(), moments(), moments(), moments(2 * ng)
    charges = []
    for i, (z, r) in enumerate(zip([28, 8], grids, strict=True)):
        np.testing.assert_allclose((coul[i] + xc[i] - v[i]) * r, 0, atol=1e-8, rtol=0)
        # Nuclear charge is the intercept of r V_Coul, not r V_PBE at finite r.
        intercept = np.polyfit(r[:6], r[:6] * coul[i][:6], 1)[1]
        np.testing.assert_allclose(intercept, -z, atol=1e-6, rtol=0)
        charges.append(simpson(4 * np.pi * r**2 * rho[i], x=r))
    np.testing.assert_allclose(
        charges,
        [float(a.get("muffin-tin")) for a in charge.findall("atom")],
        rtol=0,
        atol=1e-6,
    )
    surface = [w[-1] for w in v]
    zero = np.average(surface, weights=[r[-1] ** 2 for r in grids])
    return (
        grids,
        v,
        dict(
            iterations=len(steps),
            scf_residual=res.tolist(),
            total_core_valence=q,
            charges=charges,
            ef_Ha=ef,
            surface_Ha=surface,
            zero_Ha=zero,
            fermi_dos=float(last.get("fermidos")),
        ),
    )


def phases(p, r, v, z, zero, points):
    rv = CubicSpline(np.r_[0, r], np.r_[-z, r * (v - zero)])
    return real_space.spherical_phases(
        p,
        lambda x: rv(np.minimum(x, r[-1])) / x,
        r[-1],
        14,
        n_grid=points,
        interstitial_Ha=0.0,
    )


def modulation(grids, v, info):
    """Compute both spectra and the three-point numerical diagnostics."""
    info = info.copy()
    xyz, types = nio.geometry()
    p = np.sqrt((nio.GRID * BOHR) ** 2 + 2 * (info["ef_Ha"] - info["zero_Ha"]))
    raw = []
    checks = []
    for z, r, w in zip([28, 8], grids, v, strict=True):
        scalar, spin = phases(p, r, w, z, info["zero_Ha"], 2000)
        _, fine = phases(p[PROBE], r, w, z, info["zero_Ha"], 4000)
        checks.append(float(np.max(np.abs(np.sin(spin[PROBE] - fine)))))
        raw.append(scalar)
    print("phase checks", checks, flush=True)
    d = np.stack(raw, axis=1)[:, (types == 2).astype(int)]
    result = real_space.k_edge_chi(xyz, p / BOHR, d[:, :, :13], cubic=True)
    print("l=12", result.channels, flush=True)
    high = real_space.k_edge_chi(xyz, p[PROBE] / BOHR, d[PROBE], cubic=True)
    delta = high.full - result.full[PROBE]
    info.update(
        probe_k=nio.GRID[PROBE].tolist(),
        phase_checks=checks,
        l14_minus_l12=delta.tolist(),
        channels=[result.channels, high.channels],
        max_residual=max(result.residual.max(), high.residual.max()),
        passed_numerics=bool(
            np.all(np.array(checks) < 0.001) and np.max(abs(delta)) < 0.005
        ),
    )
    return np.column_stack(
        [nio.GRID, p / BOHR, result.single, result.full, result.residual]
    ), info


def predict(job):
    grids, v, info = fields(job)
    print(info, flush=True)
    np.savetxt(
        job / "radial.csv",
        np.vstack(
            [
                np.column_stack([np.full_like(r, z), r, w])
                for z, r, w in zip((28, 8), grids, v, strict=True)
            ]
        ),
        header="Z,r_bohr,v_Ha",
        fmt=["%d", "%.17g", "%.17g"],
        delimiter=",",
        comments="",
    )
    table, checks = modulation(grids, v, info)
    np.savetxt(
        job / "prediction.csv",
        table,
        delimiter=",",
        header="k_Ainv,p_Ainv,single_chi,full_chi,residual",
        comments="",
        fmt="%.17g",
    )
    return checks


def evaluate(prediction):
    """Replay both windows and all temperatures without using amplitude or fitting."""
    if digest(FROZEN) != HASH:
        raise ValueError("NiO fixture changed")
    k, feff, *targets = np.loadtxt(FROZEN, delimiter=",", skiprows=1).T
    x, p, single, full, residual = np.loadtxt(prediction, delimiter=",", skiprows=1).T
    np.testing.assert_array_equal(k, nio.GRID)
    np.testing.assert_array_equal(x, k)
    if (
        not np.isfinite([p, single, full, residual]).all()
        or not np.all(np.diff(p) > 0)
        or np.any((residual < 0) | (residual > 1e-9))
    ):
        raise ValueError("invalid prediction")
    scores = {}
    for name, y in (("full", full), ("single", single), ("feff10", feff)):
        brackets, directions = nio.crossings(k, y)
        scores[name] = {
            "main_crossings_Ainv": brackets.tolist(),
            "sign_after": directions.astype(int).tolist(),
        }
        for window, start in (("main", 0), ("common", 4)):
            scores[name][window] = {
                str(t): nio.score(k[start:], y[start:], target[start:])
                for t, target in zip(nio.TEMPERATURES, targets, strict=True)
            }
    return scores


def report(job, exe, checks):
    scores = evaluate(job / "prediction.csv")
    source = Path(real_space.__file__).resolve().parents[1]
    files = [
        exe,
        exe.with_name("libexcitingLib.so"),
        FROZEN,
        Path(__file__),
        Path(nio.__file__),
        Path(__file__).with_name("cu_k_fields.py"),
        Path(real_space.__file__),
        source / "constants.py",
        source / "numerics/shooting/dirac_continuum.py",
        source / "angular/spinor_harmonics.py",
        source / "angular/wigner.py",
    ]
    files += [
        job / s
        for s in (
            "Ni.xml",
            "O.xml",
            "input.xml",
            "STATE.OUT",
            "INFO.OUT",
            "info.xml",
            "WARNINGS.OUT",
            "EFERMI.OUT",
            "prediction.csv",
            "radial.csv",
        )
    ]
    result = dict(
        sha256={p.name: digest(p) for p in files},
        checks=checks,
        warnings=(job / "WARNINGS.OUT").read_text().strip(),
        scores=scores,
    )
    (job / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(checks, indent=2))
    for name, entry in scores.items():
        print(
            name,
            entry["main"]["300"],
            [key for key, item in entry["main"].items() if item["passed"]],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument(
        "--species", type=Path, default=Path.home() / "code/exciting/exciting/species"
    )
    args = parser.parse_args()
    crystal(args.job, args.species, args.exe)
    report(args.job, args.exe, predict(args.job))
