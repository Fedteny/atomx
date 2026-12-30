"""Audit the outside correction and evaluate the two predeclared lattices."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_validation as val


def assemble(folder, window):
    base = val.read("atomx", 8)
    win = np.loadtxt(window, delimiter=",", skiprows=1).reshape(10, 61, 12)
    np.testing.assert_array_equal(win[:, :, :2], base[:, :, :2])
    np.testing.assert_array_equal(win[:, :, 2], base[:, :, 6])
    mesh = {}
    meta = {}
    for n, indices in [(40, [0, 9]), (80, list(range(10)))]:
        path = folder / f"mesh{n}.csv"
        info = json.loads(path.with_suffix(".json").read_text())
        if (
            val.foil.sha256(path) != info["csv"]
            or val.foil.sha256(window) != info["sources"][window.name]
            or info["mesh"] != n
        ):
            raise ValueError("changed thermal table")
        m = np.loadtxt(path, delimiter=",", skiprows=1).reshape(len(indices), 61, 7)
        np.testing.assert_array_equal(m[:, :, :2], base[indices, :, :2])
        np.testing.assert_array_equal(
            m[:, :, 6], m[:, :, 2] - base[indices, :, 3] - m[:, :, 5]
        )
        if (
            not np.isfinite(m).all()
            or m[:, :, 4].max() > 1e-9
            or info["single_error"] > 1e-9
        ):
            raise ArithmeticError("failed propagation check")
        mesh[n] = m
        meta[n] = info
    np.testing.assert_allclose(
        mesh[80][:, :, 3], base[:, :, 2] + win[:, :, 5], rtol=0, atol=1e-9
    )
    np.testing.assert_array_equal(mesh[80][:, :, 5], win[:, :, 11])
    np.testing.assert_allclose(
        win[:, :, 4], win[:, :, 2] + win[:, :, 5:11].sum(2), rtol=0, atol=1e-9
    )
    outside = mesh[80][:, :, 6]
    error = abs(outside[[0, 9]] - mesh[40][:, :, 6]).max()
    if error >= 1e-4:
        raise ArithmeticError("mesh convergence failed")
    return dict(candidate=win[:, :, 4] + outside, window=win[:, :, 4]), dict(
        mesh_error=float(error), outside_max=float(abs(outside).max()), sources=meta
    )


def run(folder, window):
    curves, info = assemble(folder, window)
    report = val.evaluate(curves, amplitude_cases=set(map(str, val.series.T)))
    report.update(propagation=info, driver=val.foil.sha256(Path(__file__)))
    (folder / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(info["mesh_error"], info["outside_max"], report["passed"])
    for case in ["11", "293", "cooling", "aps89_derivative", "aps92_derivative"]:
        print(case, report["scores"][case]["candidate"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("window", type=Path)
    args = ap.parse_args()
    run(args.folder, args.window)
