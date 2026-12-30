"""No-fit, above-threshold point-hole convolution on the frozen Cu return."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.scattering import satellites as sat
from scripts import cu_k_intrinsic as loss
from scripts import cu_k_validation as val

D = val.D / "satellites"
K = val.foil.GRID
sha = val.foil.sha256


def extension(name, temps, grid):
    path = D / f"{name}.csv"
    meta = json.loads(path.with_suffix(".json").read_text())
    if (
        meta["csv"] != sha(path)
        or meta["sources"]["tf32.csv"] != val.transfer.TABLES["atomx"][2]
    ):
        raise ValueError("extension archive changed")
    a = np.loadtxt(path, delimiter=",", skiprows=1).reshape(len(temps), len(grid), 8)
    if not np.isfinite(a).all() or a[:, :, 7].max() > 1e-9:
        raise ArithmeticError("failed extension")
    np.testing.assert_array_equal(
        a[:, :, 0], np.broadcast_to(temps[:, None], a.shape[:2])
    )
    np.testing.assert_allclose(
        a[:, :, 1], np.broadcast_to(grid, a.shape[:2]), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(a[:, :, 6], a[:, :, 4] + a[:, :, 5], atol=1e-13, rtol=0)
    return a


def spectra():
    tf = val.read("atomx", 8)
    low = extension("threshold", val.series.T, np.arange(31) / 10)
    mid = extension("midpoints", val.series.T[[0, -1]], np.arange(1, 180, 2) / 20)
    np.testing.assert_allclose(low[:, -1], tf[:, 0], rtol=0, atol=1e-9)
    chi = np.concatenate([low[:, :-1, 6], tf[:, :, 6]], axis=1)
    fine = np.empty((2, 181))
    fine[:, ::2] = chi[[0, -1]]
    fine[:, 1::2] = mid[:, :, 6]
    return chi, fine


def kernel(bins=32, step=0.01):
    return sat.point_hole_loss(*loss.poles(bins), step_eV=step, stop_eV=sat.EV_A2 * 81)


def apply(chi, p, *, one=False):
    pmf = p.probability
    if one:
        pmf = p.intensity * np.exp(-p.mean_count)
        pmf[0] = p.probability[0]
    m, a = sat.conditional_map(
        np.linspace(0, 9, chi.shape[1]), K, pmf, step_eV=p.step_eV
    )
    return chi @ m.T, a


def run(out):
    files = [
        Path(__file__),
        Path(sat.__file__),
        Path(loss.__file__),
        loss.POLES,
        *[
            D / f"{n}.{ext}"
            for n in ("threshold", "midpoints")
            for ext in ("csv", "json")
        ],
    ]
    inputs = {p.name: sha(p) for p in files}
    chi, fine = spectra()
    p = kernel()
    result, available = apply(chi, p)
    curves = dict(
        candidate=result,
        one=apply(chi, p, one=True)[0],
        step002=apply(chi, kernel(step=0.02))[0],
        poles64=apply(chi, kernel(bins=64))[0],
    )
    refined = apply(fine, p)[0]
    limits = dict(step002=1e-4, poles64=0.005, refined=0.005)
    diff = {
        k: float(np.max(abs(a - result[[0, -1]])))
        for k, a in dict(
            step002=curves["step002"][[0, -1]],
            poles64=curves["poles64"][[0, -1]],
            refined=refined,
        ).items()
    }
    report = val.evaluate(
        curves, amplitude_cases={"11", "293", "aps89_derivative", "aps92_derivative"}
    )
    targets = val.targets()
    report.update(
        numerical_errors=diff,
        numerical_pass=all(v < limits[k] for k, v in diff.items()),
        refined={
            k: val.score(a, targets[k])
            for k, a in zip(
                ["11", "293", "cooling"],
                [*refined, refined[0] - refined[-1]],
                strict=True,
            )
        },
        kernel=dict(
            mean_count=p.mean_count,
            zero=p.probability[0],
            mean_eV=p.mean_eV,
            overflow=p.overflow,
            orders=p.orders,
            order_tail=p.order_tail,
            available_min=float(available.min()),
            available_max=float(available.max()),
        ),
    )
    if inputs != {p.name: sha(p) for p in files}:
        raise ValueError("input changed")
    report["sources"].update(inputs)
    out.mkdir(parents=True, exist_ok=True)
    table = np.dstack([val.read("atomx", 8)[:, :, :2], *curves.values()])
    csv = out / "prediction.csv"
    np.savetxt(
        csv,
        table.reshape(-1, table.shape[-1]),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv," + ",".join(curves),
    )
    report["prediction"] = sha(csv)
    (out / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(report["kernel"], diff, report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
