"""Repeat the largest Cu all-orders calculation with only temperature changed."""

import argparse
import json
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import cu_k_temperature as transfer
from scripts import excited_cu_score as foil
from scripts import tier2_cu_reference as reference
from scripts import tier2_cu_shells as shells


def feff(source, job, binaries, t):
    job.mkdir()
    inp = reference.feff_input(8)
    if (source / "feff.inp").read_text() != inp:
        raise ValueError("mismatched full calculation")
    (job / "feff.inp").write_text(inp.replace("DEBYE 293", f"DEBYE {t}"))
    for name in transfer.PATH_FILES:
        shutil.copyfile(source / name, job / name)
    with (job / "log").open("w") as log:
        for exe in ("rdinp", "ff2x"):
            subprocess.run(
                [binaries.resolve() / exe],
                cwd=job,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    text = (job / "chi.dat").read_text()
    log = (job / "log").read_text()
    if (
        "Done with module: XAS spectra" not in log
        or "POT  SCF" not in text
        or not re.search(rf"Temp=\s+{t}\.00\s+Debye_temp=\s+343\.00", text)
        or not re.search(r"614/\s*614 paths used", text)
    ):
        raise ArithmeticError(job)
    k, y = np.loadtxt(job / "chi.dat", usecols=(0, 1)).T
    return foil.on_grid(k, y), dict(
        flags=sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
        **{n: foil.sha256(job / n) for n in ("log", "chi.dat", "feff.inp")},
    )


def run(work, archive, binaries):
    out = work / "temperatures"
    out.mkdir()
    source = work / "ref/8"
    base = json.loads((source / "result.json").read_text())
    if base["binary"] != {n: foil.sha256(binaries / n) for n in foil.MODULES}:
        raise ValueError("FEFF executables changed")
    info = {
        "paths": {n: foil.sha256(source / n) for n in transfer.PATH_FILES},
        "temperature": {},
    }
    for t in transfer.T[::-1]:
        y, record = feff(source, out / str(t), binaries, t)
        if t == 293:
            np.testing.assert_array_equal(y, base["chi"])
        info["temperature"][str(t)] = dict(**record, chi=y.tolist())
    (out / "feff.json").write_text(json.dumps(info, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=3) as pool:
        fresh = {
            r: pool.submit(shells.run, archive, work / f"cu{r}.npz", r)
            for r in (6, 7, 8)
        }
        for job in fresh.values():
            job.result()
        with np.load(archive) as data:
            inputs = shells.electronic_inputs(data, 8, 12)
        paths_job = pool.submit(
            shells.closed_paths.closed_paths_temperatures,
            *inputs,
            temperatures_K=transfer.T[:-1],
            half_length_A=8,
        )
        jobs = {
            t: pool.submit(shells.propagate, inputs, int(t)) for t in transfer.T[:-1]
        }
        series = paths_job.result()
        for (t, job), paths in zip(jobs.items(), series, strict=True):
            result = shells.assemble(inputs[0], job.result(), paths)
            print(t, result["residual"].max(), flush=True)
            np.savez_compressed(
                out / f"t{t}.npz",
                **result,
                t=t,
                source=foil.sha256(archive),
                code=foil.sha256(Path(shells.__file__)),
                paths=foil.sha256(Path(shells.closed_paths.__file__)),
                debye=foil.sha256(Path(shells.debye.__file__)),
                real_space=foil.sha256(Path(shells.real_space.__file__)),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "binaries"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.work, args.archive, args.binaries)
