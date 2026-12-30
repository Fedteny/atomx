"""Frozen k²χ(k) comparison of Cu K EXAFS against 293 K foil and FEFF10."""

import argparse
import hashlib
import io
import itertools
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np

ARCHIVE = (
    Path.home()
    / "code/hyper-xas/xas-database/zenodo/15127434_EXAFS_spectra_of__metal_foils.zip"
)
MEMBER = "Cu/Cu_foil_293K_Cu_K-edge.dat"
DIGEST = "c4818dd4af5100a87c26b3f38cf60953a16f25150421426f9f5b7b0016e053d1"
GRID = np.arange(30, 91) / 10  # inverse angstrom
# Sequential FEFF10 modules through final path summation, as in bin/feff.
MODULES = [
    "rdinp",
    "dmdw",
    "atomic",
    "pot",
    "ldos",
    "screen",
    "crpa",
    "opconsat",
    "xsph",
    "fms",
    "mkgtr",
    "path",
    "genfmt",
    "ff2x",
]
NEIGHBORS = [
    xyz
    for xyz in itertools.product((-1.8075, 0, 1.8075), repeat=3)
    if xyz.count(0) == 1
]


def feff_input():
    """fcc Cu, a = 3.615 angstrom. No Debye or fitted terms."""
    lines = [
        "TITLE Cu K, fcc 3.615 A, first shell",
        "EDGE K",
        "S02 1.0",
        "CONTROL 1 1 1 1 1 1",
        "EXAFS 12.0",
        "RPATH 5.5",
        "NLEG 4",
        "CRITERIA 0 0",
        "POTENTIALS",
        "0 29 Cu",
        "1 29 Cu",
        "ATOMS",
        "0 0 0 0 Cu",
    ]
    for xyz in NEIGHBORS:
        lines.append(" ".join(map(str, xyz)) + " 1 Cu")
    return "\n".join([*lines, "END", ""])


def on_grid(k, y):
    """Validate real spectra and interpolate without extrapolating."""
    k, y = np.asarray(k), np.asarray(y)
    if (
        k.ndim != 1
        or k.size < 2
        or k.shape != y.shape
        or not np.isrealobj(k)
        or not np.isrealobj(y)
        or not np.isfinite([k, y]).all()
        or not np.all(k[1:] > k[:-1])
        or k[0] > GRID[0] + 1e-12
        or k[-1] < GRID[-1] - 1e-12
    ):
        raise ValueError("need finite real spectra on increasing k spanning 3–9 Å⁻¹")
    return np.interp(GRID, k, y)


def experiment(archive):
    with zipfile.ZipFile(archive) as z:
        raw = z.read(MEMBER)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("changed 293 K Cu foil reference")
    # k power = 2.0 in the archived header. Column 2 is already weighted.
    k, weighted = np.loadtxt(io.BytesIO(raw)).T
    return on_grid(k, weighted)


def score(k, chi, target):
    """Input theory χ is dimensionless. Target is already k²χ on GRID."""
    prediction = GRID**2 * on_grid(k, chi)
    target = np.asarray(target)
    if (
        target.shape != GRID.shape
        or not np.isrealobj(target)
        or not np.isfinite(target).all()
        or np.ptp(target) == 0
        or np.ptp(prediction) == 0
    ):
        raise ValueError("Pearson requires finite, nonconstant curves on the same grid")
    return {
        "pearson_r": float(np.corrcoef(target, prediction)[0, 1]),
        "R": float(np.sum((target - prediction) ** 2) / np.sum(target**2)),
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_feff(work, binaries):
    """Run each serial stage with error checks in a fresh job directory."""
    work.mkdir(parents=True, exist_ok=False)
    (work / "feff.inp").write_text(feff_input())
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    with (work / "feff.log").open("w") as log:
        for name in MODULES:
            subprocess.run(
                [binaries.resolve() / name],
                cwd=work,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    log = (work / "feff.log").read_text()
    text = (work / "chi.dat").read_text()
    if (
        "FEFF 10." not in text
        or "Done with module: XAS spectra" not in log
        or not re.search(r"\b14/\s*14 paths used", text)
        or "Global_sig2= 0.00000" not in text
        or "S02=1.000" not in text
    ):
        raise ValueError(
            "FEFF10 Cu reference contract failed, inspect chi.dat and feff.log"
        )
    table = np.loadtxt(work / "chi.dat")
    if table.shape[1] != 4 or not np.isfinite(table).all():
        raise ValueError("incomplete or nonfinite FEFF chi.dat")
    info = {
        "version": text.splitlines()[0].split("FEFF")[-1].strip(),
        "flags": sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
        "modules_sha256": {m: sha256(binaries / m) for m in MODULES},
        "input_sha256": sha256(work / "feff.inp"),
        "chi_sha256": sha256(work / "chi.dat"),
    }
    return table[:, 0], table[:, 1], info


def check_theory(data):
    """Match the input snapshot to the frozen FEFF geometry and numerical gates."""
    meta = json.loads(data["metadata"].item())
    xyz = data["positions_A"]
    if (
        meta["lattice_A"] != 3.615
        or xyz.shape != (13, 3)
        or not np.isrealobj(xyz)
        or np.any(xyz[0] != 0)
        or set(map(tuple, xyz[1:])) != set(NEIGHBORS)
        or not np.array_equal(data["k"], GRID)
    ):
        raise ValueError("expected the frozen fcc Cu first shell and 61-point grid")
    if (
        meta["converged"] is not True
        or meta["lmax"] != [12, 14]
        or not 0 <= meta["max_residual"] <= 1e-9
        or not meta["model"].startswith("neutral atomic DF density, local Slater")
    ):
        raise ValueError("invalid Cu atomic density or scattering model")
    residual = np.stack([data["residual"], data["residual_l14"]])
    if (
        residual.shape != (2, GRID.size)
        or not np.isrealobj(residual)
        or np.min(residual) < 0
        or np.max(residual) != meta["max_residual"]
    ):
        raise ValueError("invalid Cu residuals")
    fine = data["full_l14"]
    if fine.shape != GRID.shape or not np.isrealobj(fine):
        raise ValueError("invalid partial-wave control")
    change = np.max(np.abs(fine - data["full"]))
    if change != meta["max_abs_chi_change"] or meta["lmax_gate"] is not bool(
        change < 0.005
    ):
        raise ValueError("inconsistent partial-wave control")
    return meta


def compare(theory, archive, work, binaries):
    target = experiment(archive)
    with np.load(theory, allow_pickle=False) as data:
        meta = check_theory(data)
        scores = {m: score(data["k"], data[m], target) for m in ("single", "full")}
    k, chi, info = run_feff(work, binaries)
    scores["feff10"] = score(k, chi, target)
    passed = (
        meta["lmax_gate"]
        and scores["full"]["pearson_r"] >= 0.80
        and scores["full"]["R"] < scores["feff10"]["R"]
    )
    report = {
        "scores": scores,
        "passed": passed,
        "observable": "k^2 chi(k) [angstrom^-2]",
        "k_grid_inv_angstrom": [3.0, 9.0, 0.1],
        "reference": {
            "doi": "10.5281/zenodo.15127434",
            "member": MEMBER,
            "sha256": DIGEST,
        },
        "theory_sha256": sha256(theory),
        "theory": meta,
        "script_sha256": sha256(Path(__file__)),
        "feff10": info,
    }
    (work / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "theory", type=Path, help="NPZ: k (Å⁻¹), single and full (unweighted χ)"
    )
    parser.add_argument("work", type=Path, help="new FEFF10 job directory")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--binaries", type=Path, default=Path.home() / "code/feff10/bin/Seq"
    )
    args = parser.parse_args()
    report = compare(args.theory, args.archive, args.work, args.binaries)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
