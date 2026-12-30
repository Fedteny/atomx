"""Freeze the NiO Ni K experimental column and a single static FEFF10 control."""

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

from atomx.scattering import closed_paths
from scripts import excited_cu_score as protocol

ARCHIVE = (
    Path.home() / "code/hyper-xas/xas-database/zenodo/19785544_NiO_EXAFS_best_fit.zip"
)
DIGEST = "8c30be179be5c7d1172ef8af917daac40e3212b271e3483a96cf09b7b5bf3a69"
MD5 = "f9a020c8bed9a5de15e33bad4598ea97"
TEMPERATURES = (300, 350, 375, 400, 500, 550, 625, 725, 775, 900, 1000)
GRID = np.arange(66, 181) / 20


def read_member(raw):
    if raw.splitlines()[0].split()[:4] != [b"#", b"k", b"chi_fit", b"chi_exp"]:
        raise ValueError("unidentified experimental column")
    k, signal = np.loadtxt(io.BytesIO(raw), usecols=(0, 2), encoding="latin-1").T
    if (
        k.shape != (400,)
        or not np.isfinite(signal).all()
        or not np.array_equal(np.round(k, 10), np.arange(1, 401) / 20)
        or not np.ptp(signal)
    ):
        raise ValueError("unexpected experimental grid or signal")
    return signal[65:180]


def experiment(archive):
    raw = archive.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != DIGEST
        or hashlib.md5(raw, usedforsecurity=False).hexdigest() != MD5
    ):
        raise ValueError("changed Zenodo NiO archive")
    curves, hashes = {}, {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [
            f"NiO_green_{t}K_Ni_K_EXAFS_aver_EXAFS_best_fit.dat" for t in TEMPERATURES
        ]
        if sorted(names) != sorted(
            f for f in z.namelist() if f.endswith("_aver_EXAFS_best_fit.dat")
        ):
            raise ValueError("inconsistent NiO temperature set")
        for t, name in zip(TEMPERATURES, names, strict=True):
            member = z.read(name)
            hashes[name] = hashlib.sha256(member).hexdigest()
            curves[t] = read_member(member)
    return curves, hashes


def geometry():
    """Rock salt is a simple cubic net of spacing a/2 with alternating species."""
    grid = np.array(
        sorted(
            (
                p
                for p in itertools.product(range(-2, 3), repeat=3)
                if sum(x * x for x in p) <= 8
            ),
            key=lambda p: sum(x * x for x in p),
        )
    )
    types = 1 + grid.sum(1) % 2
    types[0] = 0
    return (4.17 / 2) * grid, types


def path_counts():
    xyz, types = geometry()
    counts = np.zeros(3, int)
    for path, mult in closed_paths._classes(xyz, types, 11.0):
        counts[len(path) - 2] += mult
    return counts.tolist()


def feff_input():
    xyz, types = geometry()
    lines = [
        "TITLE NiO Ni K rock salt 4.17 A static 6 A sphere",
        "EDGE K",
        "S02 1.0",
        "CONTROL 1 1 1 1 1 1",
        "EXAFS 12.0",
        "RPATH 5.5",
        "NLEG 4",
        "CRITERIA 0 0",
        "POTENTIALS",
        "0 28 Ni",
        "1 28 Ni",
        "2 8 O",
        "ATOMS",
    ]
    for pos, kind in zip(xyz, types, strict=True):
        symbol = "O" if kind == 2 else "Ni"
        lines.append(" ".join(f"{x:.4f}" for x in pos) + f" {kind} {symbol}")
    return "\n".join([*lines, "END", ""])


def feff(job, binaries):
    job.mkdir(parents=True)
    (job / "feff.inp").write_text(feff_input())
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    with (job / "feff.log").open("w") as log:
        for module in protocol.MODULES:
            subprocess.run(
                [binaries.resolve() / module],
                cwd=job,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    log = (job / "feff.log").read_text()
    header = (job / "chi.dat").read_text()
    records = [
        line.split()
        for line in (job / "paths.dat").read_text().splitlines()
        if "index, nleg, degeneracy" in line
    ]
    counts = [
        sum(int(float(row[2])) for row in records if int(row[1]) == n)
        for n in (2, 3, 4)
    ]
    if (
        "Done with module: XAS spectra" not in log
        or not all(
            key in header
            for key in (
                "FEFF 10.",
                "Non-SCF",
                "H-L exch",
                "Global_sig2= 0.00000",
                "S02=1.000",
            )
        )
        or not re.search(rf"\b{len(records)}/\s*{len(records)} paths used", header)
        or counts != path_counts()
    ):
        raise ValueError(
            f"FEFF10 control failed in {job}, paths {counts}, expected {path_counts()}"
        )
    table = np.loadtxt(job / "chi.dat")
    k, chi = table[:, :2].T
    if (
        table.shape[1] != 4
        or not np.isfinite(table).all()
        or not np.all(np.diff(k) > 0)
        or k[0] > GRID[0]
        or k[-1] < GRID[-1]
    ):
        raise ValueError("invalid FEFF10 chi.dat")
    return np.interp(GRID, k, chi), dict(
        version=header.splitlines()[0].split("FEFF")[-1].strip(),
        flags=sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
        geometry_path_counts=path_counts(),
        feff_path_counts=counts,
        classes=len(records),
        input_grid_exact=bool(np.isin(GRID, k).all()),
        binaries={m: protocol.sha256(binaries / m) for m in protocol.MODULES},
        files={
            f: protocol.sha256(job / f)
            for f in ("feff.inp", "feff.log", "chi.dat", "paths.dat")
        },
    )


def crossings(x, y):
    """Positions of sign reversals without weighting-dependent interpolation."""
    i = np.flatnonzero(y)
    a, b = i[:-1], i[1:]
    changed = np.sign(y[a]) != np.sign(y[b])
    return (x[a[changed]] + x[b[changed]]) / 2, np.sign(y[b[changed]])


def score(k, prediction, measured):
    k, y, z = map(np.asarray, (k, prediction, measured))
    if (
        k.ndim != 1
        or len(k) < 2
        or y.shape != k.shape
        or z.shape != k.shape
        or not np.isrealobj([k, y, z])
        or not np.isfinite([k, y, z]).all()
        or not np.all(np.diff(k) > 0)
        or k[0] <= 0
        or not np.ptp(y)
        or not np.ptp(z)
    ):
        raise ValueError("expected two nonconstant signals on a common positive grid")
    a, sa = crossings(k, y)
    b, sb = crossings(k, z)
    n = np.zeros(len(b), bool)
    for x, sign in zip(a, sa, strict=True):
        candidates = np.flatnonzero((sb == sign) & (~n) & (abs(b - x) <= 0.1 + 1e-12))
        if len(candidates):
            n[candidates[0]] = True
    match = int(n.sum())
    f1 = 2 * match / (len(a) + len(b)) if len(a) + len(b) else None
    same = int(np.sum(np.sign(y) == np.sign(z)))
    return dict(
        n=len(k),
        same=same,
        sign_agreement=same / len(k),
        measured_crossings=len(b),
        predicted_crossings=len(a),
        matched=match,
        crossing_f1=f1,
        passed=bool(same / len(k) >= 0.8 and f1 is not None and f1 >= 0.8),
    )


def run(output, archive, binaries):
    curves, hashes = experiment(archive)
    prediction, info = feff(output, binaries)
    table = output / "frozen.csv"
    np.savetxt(
        table,
        np.column_stack([GRID, prediction, *curves.values()]),
        delimiter=",",
        header="k_Ainv,feff_chi," + ",".join(f"exp_{t}K" for t in TEMPERATURES),
        comments="",
        fmt="%.17g",
    )
    report = dict(
        source="10.5281/zenodo.19785544",
        license="CC-BY-4.0",
        archive_sha256=DIGEST,
        published_md5=MD5,
        member_sha256=hashes,
        grid_Ainv=[3.30, 9.0, 0.05],
        weight="unspecified; sign and bracket scores only",
        temperature_K=list(curves),
        feff=info,
        sha256={
            p.name: protocol.sha256(p)
            for p in (
                Path(__file__),
                Path(protocol.__file__),
                Path(closed_paths.__file__),
                table,
            )
        },
    )
    for name, i in (("main", 0), ("common", 4)):
        report[name] = {
            t: score(GRID[i:], prediction[i:], v[i:]) for t, v in curves.items()
        }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report["main"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--binaries", type=Path, default=Path.home() / "code/feff10/bin/Seq"
    )
    args = parser.parse_args()
    run(args.output, args.archive, args.binaries)
