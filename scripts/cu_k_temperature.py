"""Cu foil thermal transfer on the fixed 3–9 Å⁻¹ EXAFS grid."""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from scripts import cu_k_feff as feff
from scripts import excited_cu_score as protocol

T = np.array([11, 50, 100, 150, 175, 200, 225, 250, 275, 293])
MEMBERS = tuple(f"Cu/Cu_foil_{t:03}K_Cu_K-edge.dat" for t in T)
DIGESTS = (
    "79e547e42c7a12175307970cfb7d908b81ff0147f3459b6a1873bd403a5f5e1d",
    "2fb1e43339be3fe0ae3382a4b866ebd8c0c16df0e720c149c09f829d1be23c4d",
    "31628827de19b181b1b8ab9368bd8ef321b5436b33af2714ebe28f1d852b2861",
    "9cd0803a18d401c060010f25964f5dd0ce6f5a4e8c2dda90835cc7581634c074",
    "9a6fa43617246b3fe85e74a54b9475662102d3ff932255cb34350eb0e56db8a8",
    "f57aa3bf0b68a84add83ed935b1760d35921ed7b552b7c154587d1cc4166e086",
    "fa05e82ecb9c737622eaab2dd181b8a9f8fff2d13e0b801b13cec5ce24516d23",
    "63574ab3be45e6d47d88b203f85abf69c05d53c7afe49fb49c6991be880e94b7",
    "063d9d6980ad6cec536dc289cc7eeb8e925b242af856846d8bcb9ab628bd1da9",
    protocol.DIGEST,
)
CASES = ("feff13_debye", "feff6_scf_debye")
PATH_FILES = ("phase.bin", "feff.bin", "xsect.dat", "list.dat")


def targets(archive):
    """Return experimental k²χ (Å⁻²), in ascending T order, shape (10, 61)."""
    rows = []
    with zipfile.ZipFile(archive) as z:
        for member, digest in zip(MEMBERS, DIGESTS, strict=True):
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"changed Cu foil reference: {member}")
            fields = data.decode().splitlines()
            required = ("# E0 = 8981.0", "# Energy shift = 0", "# k power = 2.0")
            if not all(line in fields for line in required):
                raise ValueError(f"incompatible Cu EXAFS header: {member}")
            k, weighted = np.loadtxt(io.BytesIO(data)).T
            rows.append(protocol.on_grid(k, weighted))
    return np.stack(rows)


def _spectrum(job, binaries, case, t, reuse):
    job.mkdir()
    text = feff.feff_input(case).replace("DEBYE 293 343", f"DEBYE {t} 343")
    (job / "feff.inp").write_text(text)
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    stages = ("rdinp", "ff2x") if reuse else protocol.MODULES
    with (job / "feff.log").open("w") as log:
        for name in stages:
            if reuse and name == "ff2x":
                for filename in PATH_FILES:
                    shutil.copyfile(reuse / filename, job / filename)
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
    count = 14 if case == "feff13_debye" else 29
    if (
        "Done with module: XAS spectra" not in log
        or "Applying Debye-Waller factors using a Correlated Debye model" not in log
        or not re.search(rf"Temp=\s+{t}\.00\s+Debye_temp=\s+343\.00", header)
        or not re.search(rf"\b{count}/\s*{count} paths used", header)
        or (
            not reuse and case == "feff6_scf_debye" and "Convergence reached" not in log
        )
        or table.shape[1] != 4
        or not np.isfinite(table).all()
    ):
        raise ValueError(f"invalid FEFF transfer: {job}")
    return protocol.on_grid(table[:, 0], table[:, 1]), {
        "chi_sha256": protocol.sha256(job / "chi.dat"),
        "input_sha256": protocol.sha256(job / "feff.inp"),
        "flags": sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
    }


def run(primary, work, archive, binaries):
    """Reuse temperature-independent EXAFS paths, verify both endpoints."""
    work.mkdir(parents=True, exist_ok=True)
    if any((work / f).exists() for f in (*CASES, "results.npz", "results.json")):
        raise FileExistsError("use a fresh temperature work directory")
    binaries = binaries.resolve()
    ref = targets(archive)
    parent = json.loads((primary / "results.json").read_text())
    modules = {m: protocol.sha256(binaries / m) for m in protocol.MODULES}
    if (
        parent["modules_sha256"] != modules
        or parent["npz_sha256"] != protocol.sha256(primary / "results.npz")
        or parent["sources_sha256"]["cu_k_feff.py"]
        != protocol.sha256(Path(feff.__file__))
        or parent["sources_sha256"]["excited_cu_score.py"]
        != protocol.sha256(Path(protocol.__file__))
    ):
        raise ValueError("primary FEFF10 calculation changed")
    report = {
        "T_K": T.tolist(),
        "members_sha256": dict(zip(MEMBERS, DIGESTS, strict=True)),
        "primary_json_sha256": protocol.sha256(primary / "results.json"),
        "script_sha256": protocol.sha256(Path(__file__)),
        "cases": {},
        "scores": {},
    }
    arrays = {"grid": protocol.GRID, "T": T}
    for case in CASES:
        base = primary / case
        out = work / case
        out.mkdir()
        if (base / "feff.inp").read_text() != feff.feff_input(case):
            raise ValueError(f"changed geometry or model: {case}")
        paths = {f: protocol.sha256(base / f) for f in PATH_FILES}
        _, low = _spectrum(out / "full_011", binaries, case, 11, reuse=None)
        if any(protocol.sha256(out / "full_011" / f) != paths[f] for f in PATH_FILES):
            raise ValueError(f"temperature-dependent path data: {case}")
        spectra, records = zip(
            *(_spectrum(out / f"{t:03}", binaries, case, t, reuse=base) for t in T),
            strict=True,
        )
        arrays[case] = np.stack(spectra)
        if (
            records[0]["chi_sha256"] != low["chi_sha256"]
            or records[-1]["chi_sha256"] != parent["cases"][case]["chi_sha256"]
        ):
            raise ValueError(f"full and reused endpoint spectra differ: {case}")
        with np.load(primary / "results.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["grid"], protocol.GRID)
            np.testing.assert_array_equal(data[case], arrays[case][-1])
        report["cases"][case] = {
            "path_files_sha256": paths,
            "full_011": low,
            "reused": records,
        }
    for case in CASES:
        report["scores"][case] = [
            protocol.score(protocol.GRID, chi, y)
            for chi, y in zip(arrays[case], ref, strict=True)
        ]
        if report["scores"][case][-1] != parent["scores"][case]:
            raise ValueError(f"293 K scores changed: {case}")
    np.savez(work / "results.npz", **arrays)
    report["npz_sha256"] = protocol.sha256(work / "results.npz")
    (work / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path, help="output from cu_k_feff.py")
    parser.add_argument("work", type=Path)
    parser.add_argument("--archive", type=Path, default=protocol.ARCHIVE)
    parser.add_argument(
        "--binaries", type=Path, default=Path.home() / "code/feff10/bin/Seq"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.primary, args.work, args.archive, args.binaries)["scores"],
            indent=2,
        )
    )
