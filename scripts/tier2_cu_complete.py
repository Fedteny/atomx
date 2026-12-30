"""All path orders allowed by 7 and 8 Å half-lengths, without changing the SCF."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from atomx.scattering import closed_paths
from scripts import excited_cu_score as foil
from scripts import tier2_cu_reference as ref
from scripts import tier2_cu_report as report
from scripts import tier2_cu_shells as shells


def independent_counts(radius):
    """Count directed returns by accumulated squared-length multisets on fcc."""
    xyz, _ = shells.sites(radius)
    d = np.linalg.norm(xyz[:, None] - xyz, axis=2)
    unit = np.min(d[d > 0])
    current = {(0, ()): 1}
    result = []
    for _ in range(1, 1 + int(2 * radius / unit)):
        following = {}
        for (site, legs), mult in current.items():
            length = unit * np.sqrt(legs).sum() + d[site]
            for j in np.flatnonzero((d[site] > 0) & (length + d[0] <= 2 * radius)):
                new = round((d[site, j] / unit) ** 2)
                key = (j, tuple(sorted((*legs, new))))
                following[key] = following.get(key, 0) + mult
        current = following
        result.append(sum(n for (i, _), n in current.items() if i == 0))
    return result[1:]


def rebuild(work, radius, binaries):
    folder = work / "complete" / str(radius)
    base = work / "ref" / str(radius)
    folder.mkdir(parents=True, exist_ok=False)
    info = json.loads((base / "result.json").read_text())
    text = ref.feff_input(radius)
    if (base / "feff.inp").read_text() != text:
        raise ValueError("different potential source")
    counts = independent_counts(radius)
    (folder / "feff.inp").write_text(text.replace("NLEG 4", f"NLEG {len(counts) + 1}"))
    records = {}
    for name in ("pot.bin", "phase.bin", "xsect.dat"):
        records[name] = foil.sha256(base / name)
        shutil.copyfile(base / name, folder / name)
    with (folder / "log").open("w") as log:
        for exe in ("rdinp", "path", "genfmt", "ff2x"):
            path = binaries.resolve() / exe
            if info["binary"][exe] != foil.sha256(path):
                raise ValueError("changed FEFF executable")
            subprocess.run(
                [path], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True
            )
            if exe == "path":
                print(radius, counts, flush=True)
    paths = [
        line.split()
        for line in (folder / "paths.dat").read_text().splitlines()
        if "index, nleg, degeneracy" in line
    ]
    observed = [
        sum(int(float(row[2])) for row in paths if int(row[1]) == n)
        for n in range(2, len(counts) + 2)
    ]
    header = (folder / "chi.dat").read_text()
    log = (folder / "log").read_text()
    ok = (
        observed == counts
        and "Done with module: XAS spectra" in log
        and "Temp= 293.00  Debye_temp= 343.00" in header
        and "POT  SCF" in header
        and "S02=1.000" in header
        and re.search(rf"\b{len(paths)}/\s*{len(paths)} paths used", header) is not None
    )
    x, y = np.loadtxt(folder / "chi.dat", usecols=(0, 1)).T
    records.update(
        {
            name: foil.sha256(folder / name)
            for name in ("feff.inp", "log", "paths.dat", "chi.dat")
        }
    )
    result = dict(
        passed=ok,
        expected=counts,
        observed=observed,
        classes=len(paths),
        hashes=records,
        flags=sorted(set(re.findall(r"IEEE_[A-Z_]+", log))),
        chi=foil.on_grid(x, y).tolist(),
    )
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(radius, observed, len(paths), ok, flush=True)


def analyze(work, archive, out):
    y = foil.experiment(foil.ARCHIVE)
    meta = dict(
        source=foil.sha256(Path(__file__)), archive=foil.sha256(archive), radii={}
    )
    curves = {}
    for r in (7, 8):
        base = work / f"cu{r}.npz"
        with np.load(base) as z:
            if z["source"] != meta["archive"]:
                raise ValueError("changed crystal model")
            if r == 7:
                with np.load(archive) as a:
                    xyz, shell = shells.sites(r)
                    d = np.stack(
                        [a["ip16_32_p_" + s][:, :13] for s in ("1_0", "16_0", "16_2")],
                        axis=1,
                    )
                    cov = closed_paths.closed_paths(
                        xyz,
                        a["ip16_32_p"],
                        d[:, (shell == 0).astype(int) + 2 * (shell == 2)],
                        a["ip16_32_electronic"] + a["ip16_32_core"],
                        half_length_A=7,
                        temperature_K=293,
                        max_legs=5,
                    )
            else:
                with np.load(work / "six.npz") as f:
                    if f["base"] != foil.sha256(base) or f["paths"] != foil.sha256(
                        Path(closed_paths.__file__)
                    ):
                        raise ValueError("changed covariance source")
                    cov = dict(f)
            np.testing.assert_array_equal(cov["count"], independent_counts(r))
            for name in ("exact", "leg"):
                np.testing.assert_array_equal(cov[name][:3], z[name])
            model = dict(
                atomx=z["full"] + (cov["exact"] - cov["leg"]).sum(0),
                matched=cov["exact"].sum(0),
            )
        refpath = work / "complete" / str(r) / "result.json"
        detail = dict(counts=cov["count"].tolist(), reference_passed=False)
        if refpath.exists():
            result = json.loads(refpath.read_text())
            detail.update(reference=result, reference_passed=result["passed"])
            if result["passed"]:
                model["feff"] = np.array(result["chi"])
        curves[r] = model
        detail.update(scores={k: report.scores(v, y) for k, v in model.items()})
        meta["radii"][r] = detail
    meta["delta"] = {
        name: max(abs(v - curves[7][name]))
        for name, v in curves[8].items()
        if name in curves[7]
    }
    meta["passed_shell"] = bool(meta["delta"]["atomx"] < 0.005)
    if "feff" in curves[8]:
        meta["aps"] = report.aps_check(curves[8])
    np.savetxt(
        out / "complete.csv",
        np.column_stack((foil.GRID, *[v for c in curves.values() for v in c.values()])),
        header="k_inv_A,"
        + ",".join(f"chi_{k}_{r}A" for r, c in curves.items() for k in c),
        delimiter=",",
        comments="",
    )
    (out / "complete.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print(meta["delta"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("binaries", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        for r in (7, 8):
            rebuild(args.work, r, args.binaries)
    analyze(args.work, args.archive, args.out)
