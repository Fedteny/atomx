"""Recompute the Cu K EXAFS FEFF10 controls with frozen experimental scoring."""

import argparse
import itertools
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from atomx import constants
from atomx.scattering import debye
from scripts import excited_cu_score as protocol

COLD_SHA = "40cb8a53afd3713147bb3be1ffda2f62c10abb2f1f004a22130296eaa8f85356"
CASES = ("feff13_cold", "feff13_debye", "feff6_debye", "feff6_scf_debye")


def feff_input(case):
    """Freeze the original first shell, then add all fcc sites within 6 Å."""
    if case not in CASES:
        raise ValueError(f"unknown FEFF control: {case}")
    text = protocol.feff_input()
    if case == "feff13_cold":
        return text
    if case.startswith("feff6_"):
        half = 3.615 / 2
        bound = int(6.0 / half)
        extra = []
        for xyz in itertools.product(range(-bound, bound + 1), repeat=3):
            r2 = sum(i * i for i in xyz)
            if sum(xyz) % 2 == 0 and 2 < r2 <= (6.0 / half) ** 2:
                extra.append(" ".join(f"{i * half:.4f}" for i in xyz) + " 1 Cu")
        text = text.replace("first shell", "6 A cluster").replace(
            "END\n", "\n".join([*extra, "END", ""])
        )
    scf = "SCF 5.0 0\n" if case == "feff6_scf_debye" else ""
    return text.replace("POTENTIALS", scf + "DEBYE 293 343\nPOTENTIALS")


def _check_paths(job, header, count, thermal):
    # GENFMT stores the average Norman radius in bohr in the v03 header.
    with (job / "feff.bin").open() as f:
        version, _, record = next(f), next(f), next(f)
    if not version.startswith("#_feff.bin v03:") or not record.startswith("#="):
        raise ValueError("unknown FEFF binary header")
    radius = float(record.split()[4])
    density = 3 / (4 * np.pi * (radius * 0.529177249) ** 3)
    # FEFF has already applied degeneracies. Verify every individual σ²
    # before accepting the sum, including paths that revisit a site.
    rows = header.split("inp sig2\n")[1].splitlines()[:count]
    sigma = {int(row.split()[1]): float(row.split()[2]) for row in rows}
    lines = iter((job / "paths.dat").read_text().splitlines())
    errors = {}
    for line in lines:
        if "index, nleg, degeneracy" not in line:
            continue
        index, nleg = map(int, line.split()[:2])
        next(lines)  # coordinates header
        vertices = np.array([next(lines).split()[:3] for _ in range(nleg)], float)
        value = (
            debye.correlated_debye_path_msrd(
                vertices,
                temperature_K=293,
                theta_K=343,
                mass_u=63.55,
                density_A3=density,
            )
            if thermal
            else 0.0
        )
        errors[index] = abs(value - sigma[index])
    if (
        set(errors) != set(range(1, count + 1))
        or not np.isfinite(list(errors.values())).all()
        or max(errors.values()) > (1e-5 if thermal else 0.0)
    ):
        raise ValueError(f"FEFF path variance mismatch: {errors}")
    return {
        "rnrmav_bohr": radius,
        "feff_density_A3": density,
        "first_shell_sigma2_A2": sigma[1],
        "max_abs_path_sigma2_error_A2": max(errors.values()),
    }


def _run_case(job, binaries, case):
    job.mkdir()
    (job / "feff.inp").write_text(feff_input(case))
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    with (job / "feff.log").open("w") as log:
        for name in protocol.MODULES:
            subprocess.run(
                [binaries / name],
                cwd=job,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    log = (job / "feff.log").read_text()
    header = (job / "chi.dat").read_text()
    table = np.loadtxt(job / "chi.dat", ndmin=2)
    thermal = case != "feff13_cold"
    scf = case == "feff6_scf_debye"
    count, total = (29, 1038) if case.startswith("feff6_") else (14, 480)
    converged = re.search(r"Convergence reached in\s+(\d+) iterations", log)
    chi_sha = protocol.sha256(job / "chi.dat")
    if (
        "FEFF 10." not in header
        or "Done with module: XAS spectra" not in log
        or "Cu K edge EXAFS using FSR corehole" not in log
        or "H-L exch" not in header
        or "Global_sig2= 0.00000" not in header
        or "S02=1.000" not in header
        or not re.search(rf"\b{count}/\s*{count} paths used", header)
        or not re.search(rf"Unique paths\s+{count},\s+total paths\s+{total}\b", log)
        or (thermal and "Temp= 293.00  Debye_temp= 343.00" not in header)
        or (not thermal and chi_sha != COLD_SHA)
        or (scf and not converged)
        or ("Non-SCF" in header) == scf
        or table.shape[1] != 4
        or not np.isfinite(table).all()
    ):
        raise ValueError(
            f"FEFF10 control failed in {job}, inspect feff.log and chi.dat"
        )
    info = {
        "version": header.splitlines()[0].split("FEFF")[-1].strip(),
        "flags": sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
        "input_sha256": protocol.sha256(job / "feff.inp"),
        "chi_sha256": chi_sha,
        "paths_sha256": protocol.sha256(job / "paths.dat"),
        "log_sha256": protocol.sha256(job / "feff.log"),
        "path_classes": count,
        "total_paths": total,
        "scf_iterations": int(converged[1]) if scf else None,
        **_check_paths(job, header, count, thermal),
    }
    return protocol.on_grid(table[:, 0], table[:, 1]), info


def run(work, archive, binaries):
    work.mkdir(parents=True, exist_ok=True)
    if any((work / f).exists() for f in (*CASES, "results.npz", "results.json")):
        raise FileExistsError("use a fresh FEFF10 work directory")
    binaries = binaries.resolve()
    report = {
        "reference": {"member": protocol.MEMBER, "sha256": protocol.DIGEST},
        "observable": "k²χ [Å⁻²] scored on 3–9 Å⁻¹, step 0.1. NPZ stores unweighted χ",
        "modules_sha256": {m: protocol.sha256(binaries / m) for m in protocol.MODULES},
        "sources_sha256": {
            Path(m).name: protocol.sha256(Path(m))
            for m in (__file__, protocol.__file__, debye.__file__, constants.__file__)
        },
        "cases": {},
    }
    arrays = {"grid": protocol.GRID}
    for case in CASES:
        arrays[case], report["cases"][case] = _run_case(work / case, binaries, case)
    target = protocol.experiment(archive)
    report["scores"] = {
        case: protocol.score(protocol.GRID, arrays[case], target) for case in CASES
    }
    np.savez(work / "results.npz", **arrays)
    report["npz_sha256"] = protocol.sha256(work / "results.npz")
    (work / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--archive", type=Path, default=protocol.ARCHIVE)
    parser.add_argument(
        "--binaries", type=Path, default=Path.home() / "code/feff10/bin/Seq"
    )
    args = parser.parse_args()
    print(json.dumps(run(args.work, args.archive, args.binaries)["scores"], indent=2))
