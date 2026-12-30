"""Transfer 8 Å complete path covariance and FEFF10 to the frozen foil series."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from atomx.scattering import closed_paths
from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report
from scripts import tier2_cu_shells as shells
from scripts import tier2_feff_batches as batches


def _assemble(work, source, xyz, t, paths):
    trace = work / "cu8.npz" if t == 293 else work / "temperatures" / f"t{t}.npz"
    with np.load(trace) as z:
        np.testing.assert_array_equal(z["xyz"], xyz)
        if (
            z["source"] != source
            or (t != 293 and z["t"] != t)
            or z["real_space"] != foil.sha256(Path(shells.real_space.__file__))
            or z["debye"] != foil.sha256(Path(shells.debye.__file__))
            or z["paths"] != foil.sha256(Path(closed_paths.__file__))
            or z["code"] != foil.sha256(Path(shells.__file__))
        ):
            raise ValueError("wrong crystal, temperature or solver source")
        for key in ("exact", "leg", "count", "classes"):
            np.testing.assert_array_equal(paths[key][:3], z[key])
        if t == 293:
            with np.load(work / "six.npz") as ref:
                if (
                    ref["source"] != source
                    or ref["base"] != foil.sha256(trace)
                    or ref["paths"] != z["paths"]
                ):
                    raise ValueError("wrong six-leg source")
                for key in ("exact", "leg", "count", "classes"):
                    np.testing.assert_array_equal(paths[key], ref[key])
        chi = z["full"] + (paths["exact"] - paths["leg"]).sum(0)
        return chi, paths["exact"].sum(0), foil.sha256(trace)


def atomx_series(work, archive, temperatures):
    """Share the electronic calculation only within a frozen temperature series."""
    source = foil.sha256(archive)
    with np.load(archive) as f:
        np.testing.assert_array_equal(f["ip16_32_k"], foil.GRID)
        inputs = shells.electronic_inputs(f, 8, 12)
    curves = closed_paths.closed_paths_temperatures(
        *inputs, temperatures_K=temperatures, half_length_A=8, max_legs=6
    )
    return [
        _assemble(work, source, inputs[0], int(t), paths)
        for t, paths in zip(temperatures, curves, strict=True)
    ]


def atomx(work, archive, t):
    return atomx_series(work, archive, [t])[0]


def feff(work, binaries, t):
    base = work / "complete/8"
    out = work / "six_temperatures" / str(t)
    out.mkdir(parents=True, exist_ok=False)
    (out / "feff.inp").write_text(
        (base / "feff.inp").read_text().replace("DEBYE 293", f"DEBYE {t}")
    )
    with (out / "run.log").open("w") as log:
        subprocess.run(
            [binaries.resolve() / "rdinp"],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    for key in series.PATH_FILES:
        shutil.copyfile(base / key, out / key)
    x, y, parts = batches.batch(out, out, 1200, binaries / "ff2x", temperature=t)
    result = foil.on_grid(x, y)
    if sum(p["count"] for p in parts) != 2359:
        raise ValueError("incomplete FEFF coverage")
    return result, parts


def run(work, archive, binaries, out):
    inputs = json.loads((work / "ref/8/result.json").read_text())
    if any(foil.sha256(binaries / n) != inputs["binary"][n] for n in ("rdinp", "ff2x")):
        raise ValueError("binary changed")
    targets = series.targets(foil.ARCHIVE)
    baseline = np.genfromtxt(out / "batches.csv", names=True, delimiter=",")
    info = dict(
        temperatures={},
        code=foil.sha256(Path(__file__)),
        source=foil.sha256(archive),
        real_space=foil.sha256(Path(shells.real_space.__file__)),
        debye=foil.sha256(Path(shells.debye.__file__)),
        shells=foil.sha256(Path(shells.__file__)),
        batches=foil.sha256(Path(batches.__file__)),
        paths=foil.sha256(Path(closed_paths.__file__)),
        feff={n: foil.sha256(work / "complete/8" / n) for n in series.PATH_FILES},
    )
    rows = []
    curves = atomx_series(work, archive, series.T)
    refs = {int(t): feff(work, binaries, int(t)) for t in series.T[::-1]}
    np.testing.assert_array_equal(refs[293][0], baseline["chi_feff_8A"])
    cold = None
    for temp, (a, m, digest), y in zip(series.T, curves, targets, strict=True):
        t = int(temp)
        z, parts = refs[t]
        models = dict(atomx=a, matched=m, feff=z)
        if t == 11:
            cold = models
        if t == 293:
            info["cooling"] = report.compare(
                {k: v - models[k] for k, v in cold.items()},
                targets[0] - targets[-1],
            )
        stats = report.compare(models, y)
        info["temperatures"][t] = dict(**stats, leg_source=digest, feff_parts=parts)
        print(t, stats["wins"], stats["atomx"]["R"], stats["feff"]["R"], flush=True)
        rows.append(np.column_stack([np.full_like(foil.GRID, t), foil.GRID, a, m, z]))
    (out / "six_temperatures.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    np.savetxt(
        out / "six_temperatures.csv",
        np.vstack(rows),
        delimiter=",",
        comments="",
        header="T_K,k_inv_A,chi_atomx,chi_matched,chi_feff",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("work", "archive", "binaries", "out"):
        p.add_argument(n, type=Path)
    args = p.parse_args()
    run(args.work, args.archive, args.binaries, args.out)
