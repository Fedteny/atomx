"""Check additive signed FEFF10 chi when FF2X runs out of path slots."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report


def records(folder):
    raw = (folder / "feff.bin").read_bytes()
    if not raw.startswith(b"#_feff.bin v03:"):
        raise ValueError("unknown FEFF version")
    header, *chunks = re.split(rb"(?m)(?=^##\s+\d+\s+\d+\s)", raw)
    table = (folder / "list.dat").read_bytes().splitlines(keepends=True)
    rows = table[3:]
    if not rows or len(chunks) != len(rows):
        raise ValueError("FEFF list and amplitude record counts differ")
    for i, (row, chunk) in enumerate(zip(rows, chunks, strict=True), 1):
        a, b = row.split(), chunk.splitlines()[0].split()
        if not (
            i == int(a[0]) == int(b[1])
            and int(a[4]) == int(b[2])
            and float(a[3]) == float(b[3])
        ):
            raise ValueError("FEFF path identity mismatch")
    return header, chunks, b"".join(table[:3]), rows


def batch(source, out, width, exe, temperature=293):
    header, blocks, top, rows = records(source)
    logdata = []
    total = []
    grid = None
    for i in range(0, len(rows), width):
        folder = out / str(width) / str(i)
        folder.mkdir(parents=True, exist_ok=False)
        ix = slice(i, i + width)
        n = len(rows[ix])
        for name in (
            "feff.inp",
            ".dimensions.dat",
            "phase.bin",
            "xsect.dat",
            "global.inp",
            "ff2x.inp",
            "geom.dat",
            "atoms.dat",
        ):
            shutil.copyfile(source / name, folder / name)
        (folder / "feff.bin").write_bytes(header + b"".join(blocks[ix]))
        (folder / "list.dat").write_bytes(top + b"".join(rows[ix]))
        with (folder / "log").open("w") as log:
            subprocess.run(
                [exe.resolve()],
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        text = (folder / "chi.dat").read_text()
        log = (folder / "log").read_text()
        used = text.split("inp sig2\n")[1].splitlines()[:n]
        if (
            not re.search(rf"\b{n}/\s*{n} paths used", text)
            or [int(r.split()[1]) for r in used] != list(range(i + 1, i + n + 1))
            or "POT  SCF" not in text
            or not re.search(
                rf"Temp=\s+{temperature}\.00\s+Debye_temp=\s+343\.00", text
            )
            or "Done with module: XAS spectra" not in log
            or "did not find path" in log
        ):
            raise ValueError(f"incomplete FF2X batch {folder}")
        x, y = np.loadtxt(folder / "chi.dat", usecols=(0, 1)).T
        if total:
            np.testing.assert_array_equal(x, grid)
        grid = x
        total.append(y)
        logdata.append(
            dict(
                first=i + 1,
                count=n,
                flags=sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
                sha256={
                    k: foil.sha256(folder / k)
                    for k in ("log", "chi.dat", "feff.bin", "list.dat")
                },
            )
        )
    return grid, np.sum(total, axis=0), logdata


def run(work, out, exe):
    base = json.loads((out / "complete.json").read_text())
    table = np.genfromtxt(out / "complete.csv", delimiter=",", names=True)
    metadata = dict(
        script=foil.sha256(Path(__file__)), binary=foil.sha256(exe), radii={}
    )
    curves = {}
    previous = None
    for r in (7, 8):
        folder = work / "complete" / str(r)
        ref = base["radii"][str(r)]["reference"]
        if (
            foil.sha256(exe)
            != json.loads((work / "ref" / str(r) / "result.json").read_text())[
                "binary"
            ]["ff2x"]
        ):
            raise ValueError("changed FF2X binary")
        if (
            ref["expected"] != ref["observed"]
            or ref["classes"] != len(records(folder)[1])
            or any(
                foil.sha256(folder / key) != val for key, val in ref["hashes"].items()
            )
        ):
            raise ValueError("unexpected path table or source")
        x, y, parts = batch(
            folder, work / "split" / str(r), 200 if r == 7 else 1200, exe
        )
        if r == 7:
            if not ref["passed"]:
                raise ValueError("missing unbatched comparison")
            other, check = np.loadtxt(folder / "chi.dat", usecols=(0, 1)).T
            control = []
        else:
            other, check, control = batch(folder, work / "split" / str(r), 1600, exe)
        np.testing.assert_array_equal(x, other)
        error = max(abs(y - check))
        if not error < 2e-7:
            raise ArithmeticError(f"{r} Å batch check {error}")
        z = foil.on_grid(x, y)
        curves[r] = z
        models = {k: table[f"chi_{k}_{r}A"] for k in ("atomx", "matched")}
        models["feff"] = z
        stats = report.compare(models, foil.experiment(foil.ARCHIVE))
        stats.update(
            parts=parts, control=control, max_error=error, paths=ref["classes"]
        )
        if r == 8:
            metadata["aps"] = report.aps_check(models)
            metadata["max_change"] = max(abs(z - previous))
        previous = z
        metadata["radii"][r] = stats
        print(r, error, stats["feff"], flush=True)
    (out / "batches.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    np.savetxt(
        out / "batches.csv",
        np.column_stack([foil.GRID, *curves.values()]),
        delimiter=",",
        header="k_inv_A,chi_feff_7A,chi_feff_8A",
        comments="",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "out", "exe"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run(args.work, args.out, args.exe)
