"""Frozen Cu optical empty-band diagnostic for the serial exciting build."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from scripts.cu_k_fields import digest
from scripts.cu_k_lapw import A
from scripts.cu_k_optical import optical_moments

N_MESH = 16
W = np.arange(2401) * (6 / 2401)


def _inputs(base, exe):
    with np.load(base / "elf.npz") as data:
        info = json.loads(data["metadata"].item())
    for f in (
        base / "input.xml",
        base / "Cu.xml",
        exe,
        exe.with_name("libexcitingLib.so"),
    ):
        if digest(f) != info["sha256"][f.name]:
            raise ValueError(f"original 16³ reference changed: {f}")
    tree = ET.parse(base / "input.xml")
    gs = tree.find("groundstate")
    if info["mesh"] != N_MESH or gs.get("nempty") != "32" or gs.get("rgkmax") != "8":
        raise ValueError("expected the 16³ 32-empty optical reference")
    gs.set("nempty", "72")
    gs.set("rgkmax", "10")
    return tree


def launch(base, wide, exe):
    tree = _inputs(base, exe)
    wide.mkdir()
    (wide / "Cu.xml").write_bytes((base / "Cu.xml").read_bytes())
    tree.write(wide / "input.xml")
    with (wide / "run.log").open("w") as log:
        subprocess.run(
            [exe.resolve()], cwd=wide, stdout=log, stderr=subprocess.STDOUT, check=True
        )


def records(path, bands):
    """Unformatted direct-access (vkl, nstsv, values) and (xyz,i,j) PMAT."""
    grid = np.loadtxt(path / "KPOINTS.OUT", skiprows=1)
    nk = len(grid)
    if nk != 145 or np.any(grid[:, -1] < bands):
        raise ValueError("unexpected 16³ grid or matrix size")

    def values(name):
        dtype = [("k", "<f8", 3), ("n", "<i4"), ("x", "<f8", bands)]
        rows = np.fromfile(path / name, dtype=dtype)
        if len(rows) != nk or np.any(rows["n"] != bands):
            raise ValueError("unrecognized direct-access record")
        np.testing.assert_allclose(rows["k"], grid[:, 1:4], rtol=0, atol=1e-10)
        return rows["x"]

    energy, occ = values("EVALSV.OUT"), values("OCCSV.OUT")
    ef = float(np.loadtxt(path / "EFERMI.OUT"))
    text = np.array(
        [
            line.split()[1:]
            for line in (path / "EIGVAL.OUT").read_text().splitlines()
            if len(line.split()) == 3 and ":" not in line
        ],
        float,
    ).reshape(nk, bands, 2)
    np.testing.assert_allclose(energy, text[..., 0], atol=1e-8, rtol=0)
    np.testing.assert_allclose(occ, text[..., 1], atol=1e-8, rtol=0)
    pmat = (
        np.fromfile(path / "PMAT.OUT", dtype="<c16")
        .reshape(nk, bands, bands, 3)
        .swapaxes(1, 2)
    )
    return energy, occ, ef, pmat, grid


def weights_33(path, grid):
    """Fold the 4096 rotations by the first symmetry matching each full k.

    In this cubic Cartesian frame each rotation merely selects a signed
    component. The sign drops out of |p|². Do not replace this selection
    with a uniform trace if the retained band window cuts a multiplet.
    """
    lines = (path / "SYMCRYS.OUT").read_text().splitlines()
    rotations = [
        np.array([line.split() for line in lines[i + 1 : i + 4]], int)
        for i, row in enumerate(lines)
        if row.strip() == "spatial rotation :"
    ]
    if len(rotations) != 48:
        raise ValueError("expected 48 cubic operations")
    nz = N_MESH
    mapping = np.full((nz,) * 3, -1, int)
    mapping[tuple(np.rint(grid[:, 1:4] * nz).astype(int).T % nz)] = np.arange(len(grid))
    full = np.indices(mapping.shape).reshape(3, -1).T
    count = np.zeros((len(grid), 3), int)
    lattice = np.ones((3, 3)) - np.eye(3)
    for s in rotations:
        row = (lattice @ s @ np.linalg.inv(lattice))[2]
        if np.sum(abs(row)) != 1:
            raise ValueError("expected signed Cartesian permutation")
        j = mapping[tuple((full @ s).T % nz)]
        np.add.at(count[:, np.argmax(abs(row))], j[j >= 0], 1)
        full = full[j < 0]
    if len(full):
        raise ValueError("incomplete Brillouin zone")
    weights = count / nz**3
    np.testing.assert_allclose(weights.sum(axis=1), grid[:, 7], atol=1e-11, rtol=0)
    return weights


def dielectric(energy, occ, ef, pmat, weights, bands):
    """Reproduce exciting src_optics/dielmat.f90 for Cu, with explicit band cap."""
    if np.any(occ[:, bands:] != 0) or np.any(energy[:, bands:] <= ef):
        raise ValueError("cannot truncate occupied bands")
    e, f = energy[:, :bands], occ[:, :bands]
    p2 = np.einsum("kijc,kc->kij", abs(pmat[:, :bands, :bands]) ** 2, weights)
    drude = (
        2
        * np.sum(np.diagonal(p2, axis1=1, axis2=2) * np.exp(-(((e - ef) / 0.01) ** 2)))
        / (0.01 * np.sqrt(np.pi))
    )
    k, i, j = np.nonzero((e[:, :, None] <= ef) & (e[:, None, :] > ef))
    gap = e[k, j] - e[k, i]
    take = gap > 1e-8
    g = gap[take]
    a = (p2[k, i, j] * f[k, i] * (1 - f[k, j] / 2))[take]
    pref = 4 * np.pi / (A**3 / 4)
    # Fortran CMPLX(0.d0,swidth) without kind first rounds to complex64.
    z = W + 1j * float(np.float32(0.01))
    eps = 1 - pref * drude / z**2
    for start in range(0, len(g), 512):
        s = slice(start, start + 512)
        eps -= 2 * pref * ((a[s] / g[s]) @ (1 / (z**2 - g[s, None] ** 2)))
    return eps, np.sqrt(pref * drude)


def coverage(energy, ef, bands):
    upper = energy[:, bands - 1] - ef
    return dict(
        min_Emax_Ha=float(upper.min()),
        max_Emax_Ha=float(upper.max()),
        covers_6Ha=bool(np.all(upper >= 6.0)),
    )


def validate(path, bands):
    if "Convergence targets achieved" not in (path / "INFO.OUT").read_text():
        raise ValueError("SCF convergence marker missing")
    step = ET.parse(path / "info.xml").findall(".//iter")[-1]
    residuals = [abs(float(step.get(name))) for name in ("rms", "deltae", "chgdst")]
    if not np.all(np.array(residuals) <= [1e-6, 1e-7, 1e-6]):
        raise ArithmeticError("SCF failed")
    w, re, im = np.loadtxt(path / "EPSILON_33.OUT").T
    ww, loss = np.loadtxt(path / "LOSS_33.OUT").T
    np.testing.assert_array_equal(w, ww)
    np.testing.assert_allclose(w, W, atol=5.1e-10, rtol=0)
    eps = re + 1j * im
    plasma = float((path / "PLASMA_33.OUT").read_text().split()[0])
    m = optical_moments(w, loss, eps)
    e, f, ef, p, g = records(path, bands)
    weights = weights_33(path, g)
    np.testing.assert_allclose(
        weights.sum(axis=1) @ f.sum(axis=1), 17.0, atol=1e-6, rtol=0
    )
    a = (e, f, ef, p, weights)
    pred, freq = dielectric(*a, bands)
    check = {
        "eps_relative_L2": np.linalg.norm(pred - eps) / np.linalg.norm(eps),
        "loss_relative_L2": np.linalg.norm(-(1 / pred).imag - loss)
        / np.linalg.norm(loss),
        "plasma_relative": abs(freq / plasma - 1),
    }
    print(path, bands, check, flush=True)
    if not max(check.values()) < 1e-7:
        raise ArithmeticError("optical replay failed")
    m.update(
        coverage(e, ef, bands),
        checks=check,
        plasma_Ha=plasma,
        scf=residuals,
        mesh=N_MESH,
        nempty=bands - 9,
    )
    return a, w, loss, eps, m


def analyze(base, wide, exe):
    if ET.tostring(_inputs(base, exe).getroot()) != (
        wide / "input.xml"
    ).read_bytes() or digest(base / "Cu.xml") != digest(wide / "Cu.xml"):
        raise ValueError("wrong Cu optical inputs")
    _, _, _, _, old = validate(base, 41)
    args, w, loss, eps, meta = validate(wide, 81)
    if not meta["covers_6Ha"]:
        raise ArithmeticError("72 empty bands insufficient")
    reduced, plasma = dielectric(*args, 41)
    elf = -(1 / reduced).imag
    short = optical_moments(w, elf, reduced)
    short.update(
        coverage(args[0], args[2], 41), mesh=N_MESH, nempty=32, plasma_Ha=plasma
    )
    short["edge_gaps_below_1e-6_Ha"] = int(
        np.sum(args[0][:, 41] - args[0][:, 40] < 1e-6)
    )
    files = [
        "input.xml",
        "Cu.xml",
        "KPOINTS.OUT",
        "EIGVAL.OUT",
        "EVALSV.OUT",
        "OCCSV.OUT",
        "EFERMI.OUT",
        "SYMCRYS.OUT",
        "info.xml",
        "INFO.OUT",
        "STATE.OUT",
        "PMAT.OUT",
        "EPSILON_33.OUT",
        "LOSS_33.OUT",
        "PLASMA_33.OUT",
    ]
    hashes = {
        f.name: digest(f)
        for f in (
            exe,
            exe.with_name("libexcitingLib.so"),
            Path(__file__),
            Path(__file__).with_name("cu_k_optical.py"),
        )
    }
    for label, dirpath in (("base", base), ("wide", wide)):
        hashes.update({label + "/" + s: digest(dirpath / s) for s in files})
    for name, spectrum, dielectric_data, info in (
        ("elf", loss, eps, meta),
        ("n32", elf, reduced, short),
    ):
        print(name, info)
        info = dict(info, rgkmax=10, base_replay=old, sha256=hashes)
        np.savez_compressed(
            wide / (name + ".npz"),
            energy=w,
            elf=spectrum,
            eps=dielectric_data,
            metadata=json.dumps(info, allow_nan=False),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("wide", type=Path)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    if not args.reuse:
        launch(args.base, args.wide, args.exe)
    analyze(args.base, args.wide, args.exe)
