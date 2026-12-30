"""Refine every Cu phase table and the six-leg window to l=14 at both endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_temperature as series
from scripts import tier2_cu_predict as cu
from scripts import tier2_cu_report as report

HERE = Path(__file__).resolve().parent


def run(archive, folder):
    if cu.foil.sha256(archive) == cu.TF_IDENTITY["source_sha256"]:
        ref = HERE.parent / "dispersion/tf32.csv"
        expected = json.loads(ref.with_suffix(".json").read_text())["csv_sha256"]
        raw = np.loadtxt(ref, delimiter=",", skiprows=1).reshape(10, 61, 8)
        old = raw[[0, -1]][:, :, [0, 1, 3, 2, 4, 6, 7]]
        with np.load(archive) as f:
            p, eta = f["p"], f["core"] + f["electronic"]
            phases = np.stack([f[z] for z in cu.SITE_TABLES], axis=1)
        compact = cu.TF_COMPACT
    else:
        ref = HERE / "ten.csv"
        expected = json.loads((HERE / "ten.json").read_text())["hashes"][ref.name]
        old = np.loadtxt(ref, delimiter=",", skiprows=1).reshape(10, 61, 7)[[0, -1]]
        p, phases, eta = cu.bend.source(archive, lmax=14)
        compact = cu.COMPACT
    if cu.foil.sha256(ref) != expected:
        raise ValueError("changed baseline")
    (xyz, k, d, atten), _ = cu.inputs(compact)
    np.testing.assert_array_equal(p, k)
    np.testing.assert_array_equal(eta, atten)
    ids = np.where(
        np.linalg.norm(xyz, axis=1) == 0,
        0,
        np.where(np.isclose(np.linalg.norm(xyz, axis=1), cu.bend.R), 1, 2),
    )
    full_d = phases[:, ids]
    np.testing.assert_array_equal(full_d[:, :, :13], d)
    inputs = xyz, p, full_d, eta
    assert full_d.shape == (61, 177, 15)
    temps = [11, 293]
    paths = cu.closed_paths.closed_paths_temperatures(
        *inputs, half_length_A=8, max_legs=6, temperatures_K=temps
    )
    results = cu.propagate_series(inputs, temps, "reciprocal")
    rows = []
    for t, r, item in zip(temps, results, paths, strict=True):
        np.testing.assert_array_equal(item["count"], cu.COUNT)
        np.testing.assert_array_equal(item["classes"], cu.CLASSES)
        chi = cu.shells.assemble(xyz, r, item)["chi"]
        z = cu.bend.correction(t, p, phases, eta)
        rows.append(
            np.stack(
                [
                    np.full_like(k, t),
                    cu.GRID,
                    r.full,
                    r.single,
                    chi,
                    chi + z,
                    r.residual,
                ],
                axis=1,
            )
        )
    rows = np.array(rows)
    np.testing.assert_array_equal(rows[:, :, :2], old[:, :, :2])
    output = folder / "refined.csv"
    np.savetxt(
        output,
        rows.reshape(-1, 7),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv,full,single,chi,bent,residual",
    )
    targets = series.targets(cu.foil.ARCHIVE)[[0, -1]]
    check = {}
    for j, label in enumerate(("full", "single", "chi", "bent"), 2):
        check[label] = {}
        for i, t in enumerate(temps):
            delta = float(abs(rows[i, :, j] - old[i, :, j]).max())
            check[label][t] = dict(
                max_abs=delta,
                old=report.scores(old[i, :, j], targets[i]),
                refined=report.scores(rows[i, :, j], targets[i]),
            )
    files = [
        Path(__file__),
        archive,
        output,
        ref,
        *(
            Path(m.__file__)
            for m in [
                cu,
                cu.reciprocal,
                cu.closed_paths,
                cu.bend,
                cu.real_space,
                cu.shells,
                cu.debye,
                report,
                series,
                cu.foil,
            ]
        ),
    ]
    data = dict(
        channels=results[0].channels,
        checks=check,
        hashes={z.name: cu.foil.sha256(z) for z in files},
        max_residual=float(rows[:, :, 6].max()),
    )
    (folder / "refined.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(data["channels"], data["max_residual"], flush=True)
    for name, record in check.items():
        errors = [v["max_abs"] for v in record.values()]
        print(name, errors)
        if not max(errors) < 0.005:
            raise ArithmeticError("refinement failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.archive, args.folder)
