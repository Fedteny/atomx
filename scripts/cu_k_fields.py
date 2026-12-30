"""Extract spherical Cu potentials. File order follows exciting writestate.f90."""

import argparse
import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.io import FortranFile

from atomx.constants import HARTREE_EV
from scripts.cu_k_lapw import RMT, cell, write_input


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_state(path, count):
    """Read unpolarized real l=0 muffin-tin moments, checking record lengths."""
    with FortranFile(path, "r") as f:

        def integer():
            return int(f.read_ints(np.int32).item())

        f.read_record("u1")
        ns = 1 + int(count > 1)
        if [integer(), integer()] != [0, ns]:
            raise ValueError("unexpected spin or species")
        nlm, nr = integer(), integer()
        radii = []
        for atoms in [1] if ns == 1 else [1, count - 1]:
            if (integer(), integer()) != (atoms, nr):
                raise ValueError("incorrect Cu mesh or atom count")
            radii.append(f.read_reals())
        r = radii[0]
        if (
            len(r) != nr
            or not np.all(np.diff(r) > 0)
            or abs(r[-1] - RMT) > 1e-10
            or not np.array_equal(r, radii[-1])
        ):
            raise ValueError("incompatible Cu grids")
        ngrid = np.prod(f.read_ints())
        ng = integer()
        if [integer(), integer(), integer()] != [0, 1, 0]:
            raise ValueError("expected scalar field without LDA+U")
        integer()
        size = nlm * nr * count

        def field(extra=0):
            a = f.read_reals()
            if a.size != size + ngrid + extra or not np.isfinite(a).all():
                raise ValueError("invalid field record")
            return a[:size].reshape(count, nr, nlm)[:, :, 0] / np.sqrt(4 * np.pi)

        rho, coul, xc, v = field(), field(), field(), field(2 * ng)
    np.testing.assert_allclose((coul + xc - v) * r, 0, atol=1e-8, rtol=0)
    np.testing.assert_allclose(r[0] * v[:, 0], -29, atol=1e-3, rtol=0)
    return r, rho, v


def extract(path, count, species):
    _, _, shell = cell(count)
    with tempfile.TemporaryDirectory() as tmp:
        write_input(Path(tmp), species, count)
        files = [p.name for p in Path(tmp).glob("*.xml")]
        if any((path / p).read_bytes() != (Path(tmp) / p).read_bytes() for p in files):
            raise ValueError("SCF inputs do not match the prescribed Cu cell")
    if "Convergence targets achieved" not in (path / "INFO.OUT").read_text():
        raise ArithmeticError("absent SCF convergence marker")
    steps = ET.parse(path / "info.xml").findall(".//iter")
    last = steps[-1]
    res = np.array([abs(float(last.get(x))) for x in ("rms", "deltae", "chgdst")])
    if not np.all(res <= [1e-6, 1e-7, 1e-6]):
        raise ArithmeticError("failed final SCF residuals")
    charge = last.find("charges")
    hole = int(count > 1)
    q = [float(charge.get(name)) for name in ("totalcharge", "core", "valence")]
    np.testing.assert_allclose(
        q, [29 * count, 12 * count - hole, 17 * count + hole], rtol=0, atol=1e-6
    )
    ef = float(last.find("energies").get("fermiEnergy"))
    np.testing.assert_allclose(ef, np.loadtxt(path / "EFERMI.OUT"), rtol=0, atol=1e-8)
    r, rho, v = read_state(path / "STATE.OUT", count)
    mt = simpson(4 * np.pi * r**2 * rho, x=r)
    np.testing.assert_allclose(
        mt,
        [float(x.get("muffin-tin")) for x in charge.findall("atom")],
        rtol=0,
        atol=1e-6,
    )
    # The most distant class serves as bulk reference on each periodic cell.
    zero = v[shell == shell.max(), -1].mean()
    info = dict(
        iterations=len(steps),
        residuals=res.tolist(),
        total_core_valence=q,
        ef_Ha=ef,
        zero_Ha=zero,
        inner_eV=(ef - zero) * HARTREE_EV,
        interstitial_electrons=float(charge.get("interstitial")),
        input_sources=json.loads((path / "source.json").read_text()),
        files={
            s: digest(path / s)
            for s in sorted(
                files
                + ["STATE.OUT", "info.xml", "INFO.OUT", "EFERMI.OUT", "WARNINGS.OUT"]
            )
        },
        warnings=(path / "WARNINGS.OUT").read_text().strip(),
        shells={},
    )
    fields = {}
    for s in np.unique(shell):
        at = shell == s
        value = v[at].mean(0)
        spread = np.max(abs((v[at] - value) * r))
        if spread > 1e-7:
            raise ArithmeticError("symmetry broken within a shell")
        info["shells"][str(s)] = dict(
            sites=int(at.sum()),
            mt_electrons=mt[at].mean(),
            surface_eV=(value[-1] - zero) * HARTREE_EV,
            max_rV_spread=spread,
        )
        fields[f"v{count}_{s}"] = value - zero
        fields[f"rho{count}_{s}"] = rho[at].mean(0)
    return r, fields, info


def run(root, species, output):
    arrays, summary = {}, {}
    for n in (1, 8, 16):
        radius, fields, info = extract(root / str(n), n, species)
        np.testing.assert_array_equal(radius, arrays.setdefault("r", radius))
        arrays.update(fields)
        summary[str(n)] = info
        if n > 1:
            info["charge_replaced_in_MT"] = (
                1
                + info["shells"]["0"]["mt_electrons"]
                - summary["1"]["shells"]["0"]["mt_electrons"]
            )
    np.savez_compressed(output, **arrays, metadata=json.dumps(summary, allow_nan=False))
    print(
        json.dumps(
            {n: {k: x[k] for k in ("inner_eV", "shells")} for n, x in summary.items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--species",
        type=Path,
        default=Path.home() / "code/exciting/exciting/species/Cu.xml",
    )
    args = ap.parse_args()
    run(args.root, args.species, args.output)
