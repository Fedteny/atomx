"""Independent FEFF10 rerun for the 6/7/8 Å Cu shell comparison."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from scripts import excited_cu_score as foil
from scripts.tier2_cu_shells import sites


def feff_input(radius):
    xyz, _ = sites(radius)
    lines = [
        f"TITLE Cu K 293 K radius {radius} A",
        "EDGE K",
        "S02 1.0",
        "CONTROL 1 1 1 1 1 1",
        "EXAFS 12.0",
        f"RPATH {radius:.1f}",
        "NLEG 4",
        "CRITERIA 0 0",
        "SCF 5.0 0",
        "DEBYE 293 343",
        "POTENTIALS",
        "0 29 Cu",
        "1 29 Cu",
        "ATOMS",
        "0 0 0 0 Cu",
    ]
    for pos in xyz[1:]:
        lines.append(" ".join(f"{x:.4f}" for x in pos) + " 1 Cu")
    return "\n".join(lines + ["END", ""])


def run(path, binaries, radius):
    path.mkdir(parents=True, exist_ok=False)
    (path / "feff.inp").write_text(feff_input(radius))
    with (path / "log").open("w") as f:
        for name in foil.MODULES:
            subprocess.run(
                [binaries.resolve() / name],
                cwd=path,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
    log = (path / "log").read_text()
    header = (path / "chi.dat").read_text()
    records = [
        s.split()
        for s in (path / "paths.dat").read_text().splitlines()
        if "index, nleg, degeneracy" in s
    ]
    count = [
        sum(int(float(r[2])) for r in records if int(r[1]) == n) for n in (2, 3, 4)
    ]
    if (
        not re.search(r"Convergence reached in\s+\d+ iterations", log)
        or not re.search(rf"\b{len(records)}/\s*{len(records)} paths used", header)
        or not all(
            test in header
            for test in (
                "FEFF 10.",
                "H-L exch",
                "S02=1.000",
                "Temp= 293.00  Debye_temp= 343.00",
            )
        )
        or "Done with module: XAS spectra" not in log
    ):
        raise ValueError(f"check FEFF10 termination and model in {path}")
    print(radius, len(records), count, flush=True)
    k, chi = np.loadtxt(path / "chi.dat", usecols=(0, 1)).T
    meta = dict(
        count=count,
        classes=len(records),
        binary={n: foil.sha256(binaries / n) for n in foil.MODULES},
        files={
            n: foil.sha256(path / n)
            for n in ("feff.inp", "log", "paths.dat", "chi.dat")
        },
        flags=sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
        chi=foil.on_grid(k, chi).tolist(),
    )
    (path / "result.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("binaries", type=Path)
    args = p.parse_args()
    for r in (6, 7, 8):
        run(args.path / str(r), args.binaries, r)
