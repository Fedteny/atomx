"""Check the 6 Å half-path limit with fixed 79-site Cu FEFF10 SCF inputs."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from scripts import cu_k_feff as feff
from scripts import cu_k_temperature as transfer
from scripts import excited_cu_score as protocol

BASE = "feff6_scf_debye"
CASE = "feff6_scf_extent"
SCF_FILES = ("pot.bin", "phase.bin", "xsect.dat")


def feff_input(t):
    if t not in transfer.T:
        raise ValueError("expected a measured Cu foil temperature")
    return (
        feff.feff_input(BASE)
        .replace("RPATH 5.5", "RPATH 6.0")
        .replace("DEBYE 293 343", f"DEBYE {t} 343")
    )


def half_lengths(text):
    """Enumerate all directed closed paths up to the specified half-length."""
    atoms = text.split("ATOMS\n")[1].split("END")[0]
    xyz = np.loadtxt(atoms.splitlines(), usecols=(0, 1, 2))
    limit = float(text.split("RPATH ")[1].split()[0])
    d = np.linalg.norm(xyz[:, None] - xyz, axis=-1)
    np.fill_diagonal(d, np.inf)
    if 5 * d.min() <= 2 * limit:
        raise ValueError("four legs do not cover this cutoff")

    def allowed(values):
        return values[values <= 2 * limit] / 2

    # The middle vertex can revisit the absorber. Only immediate self-legs
    # are forbidden. Each slab covers one fixed middle vertex.
    return {
        2: np.sort(allowed(2 * d[0])),
        3: np.sort(allowed(d[0, :, None] + d + d[0, :])),
        4: np.sort(
            np.concatenate(
                [
                    allowed(d[0, :, None] + d[:, i, None] + d[i, :] + d[0, :])
                    for i in range(len(d))
                ]
            )
        ),
    }


def check_counts(lines):
    """Require contiguous ordinals and the full multiplicity per leg count."""
    expected = half_lengths(feff_input(293))
    records = [line.split() for line in lines if "index, nleg, degeneracy" in line]
    if [int(r[0]) for r in records] != list(range(1, 42)):
        raise ValueError("missing or out-of-order path classes")
    summary = {}
    for nleg, lengths in expected.items():
        selected = [r for r in records if int(r[1]) == nleg]
        deg = np.array([float(r[2]) for r in selected])
        if np.any(deg <= 0) or np.any(deg != np.floor(deg)):
            raise ValueError("expected positive integer path multiplicities")
        observed = np.repeat([float(r[-1]) for r in selected], deg.astype(int))
        # paths.dat prints distances with four decimal places in Å.
        np.testing.assert_allclose(np.sort(observed), lengths, rtol=0, atol=5.1e-5)
        summary[nleg] = {"classes": len(selected), "paths": len(lengths)}
    return summary


def _job(job, binaries, t, source=None, build_paths=False):
    job.mkdir()
    (job / "feff.inp").write_text(feff_input(t))
    stages = protocol.MODULES
    if source is not None:
        files = SCF_FILES if build_paths else transfer.PATH_FILES
        for filename in files:
            shutil.copyfile(source / filename, job / filename)
        stages = (
            ("rdinp", "path", "genfmt", "ff2x") if build_paths else ("rdinp", "ff2x")
        )
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    with (job / "feff.log").open("w") as log:
        for name in stages:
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
    if (
        "Done with module: XAS spectra" not in log
        or "Applying Debye-Waller factors using a Correlated Debye model" not in log
        or not re.search(rf"Temp=\s+{t}\.00\s+Debye_temp=\s+343\.00", header)
        or not re.search(r"\b41/\s*41 paths used", header)
        or "POT  SCF" not in header
        or "S02=1.000" not in header
        or "Rmax= 6.000" not in header
        or table.shape[1] != 4
        or not np.isfinite(table).all()
    ):
        raise ValueError(f"FEFF10 cutoff contract failed in {job}")
    return protocol.on_grid(table[:, 0], table[:, 1]), {
        "input_sha256": protocol.sha256(job / "feff.inp"),
        "chi_sha256": protocol.sha256(job / "chi.dat"),
        "flags": sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
    }


def run(work, archive, binaries, primary=None):
    """Use a fresh SCF or reuse the frozen 5.5 Å potential and phase inputs."""
    work.mkdir(parents=True, exist_ok=True)
    if any((work / f).exists() for f in ("build", "results.npz", "results.json")):
        raise FileExistsError("use a fresh cutoff work directory")
    binaries = binaries.resolve()
    modules = {m: protocol.sha256(binaries / m) for m in protocol.MODULES}
    report = {
        "T_K": transfer.T.tolist(),
        "modules_sha256": modules,
        "sources_sha256": {
            Path(src).name: protocol.sha256(Path(src))
            for src in (
                __file__,
                protocol.__file__,
                transfer.__file__,
                feff.__file__,
                feff.debye.__file__,
                feff.constants.__file__,
            )
        },
        "members_sha256": dict(zip(transfer.MEMBERS, transfer.DIGESTS, strict=True)),
    }
    build = work / "build"
    source = None
    if primary is not None:
        manifest = json.loads((primary / "results.json").read_text())
        source = primary / BASE
        previous = manifest["cases"][BASE]
        if (
            manifest["modules_sha256"] != modules
            or (source / "feff.inp").read_text() != feff.feff_input(BASE)
            or previous["chi_sha256"] != protocol.sha256(source / "chi.dat")
            or previous["log_sha256"] != protocol.sha256(source / "feff.log")
        ):
            raise ValueError("inconsistent primary SCF identity")
        report["primary_json_sha256"] = protocol.sha256(primary / "results.json")
    _, build_info = _job(build, binaries, 293, source=source, build_paths=True)
    scf_log = ((source or build) / "feff.log").read_text()
    convergence = re.search(r"Convergence reached in\s+(\d+) iterations", scf_log)
    if not convergence:
        raise ValueError("SCF did not converge")
    report["scf_iterations"] = int(convergence[1])
    report["build"] = build_info
    report["build_sha256"] = {
        name: protocol.sha256(build / name)
        for name in {*SCF_FILES, *transfer.PATH_FILES, "paths.dat"}
    }
    report["paths_by_legs"] = check_counts(
        (build / "paths.dat").read_text().splitlines()
    )
    report["thermal_check"] = feff._check_paths(
        build, (build / "chi.dat").read_text(), 41, True
    )
    spectra, records = zip(
        *(_job(work / f"{t:03}", binaries, t, source=build) for t in transfer.T),
        strict=True,
    )
    if records[-1]["chi_sha256"] != build_info["chi_sha256"]:
        raise ValueError("293 K path reuse changed the spectrum")
    report["reused"] = records
    report["scores"] = {
        CASE: [
            protocol.score(protocol.GRID, chi, y)
            for chi, y in zip(spectra, transfer.targets(archive), strict=True)
        ]
    }
    np.savez(
        work / "results.npz",
        grid=protocol.GRID,
        T=transfer.T,
        **{CASE: np.stack(spectra)},
    )
    report["npz_sha256"] = protocol.sha256(work / "results.npz")
    (work / "results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--primary", type=Path, help="reuse SCF from cu_k_feff.py")
    parser.add_argument("--archive", type=Path, default=protocol.ARCHIVE)
    parser.add_argument(
        "--binaries", type=Path, default=Path.home() / "code/feff10/bin/Seq"
    )
    args = parser.parse_args()
    report = run(args.work, args.archive, args.binaries, args.primary)
    print(json.dumps(report["scores"], indent=2))
