"""Recompute the threshold extension or interleaved points with fixed Cu fields."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_intrinsic as loss
from scripts import cu_k_solid as solid
from scripts import cu_k_temperature as series
from scripts import tier2_cu_predict as cu

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "dispersion"
sha = cu.foil.sha256


def physics(fields, k):
    prior = json.loads((PREVIOUS / "tf32.json").read_text())
    if sha(fields) != prior["fields_sha256"]:
        raise ValueError("changed Cu all-electron fields")
    kf, w, g = loss.poles(32)
    with np.load(fields) as f:
        info = json.loads(f["metadata"].item())["1"]
        result = solid.propagation(
            k,
            info["inner_eV"] / solid.HARTREE_EV,
            poles=(w, g),
            interstitial_electrons=info["interstitial_electrons"],
            dispersion="thomas_fermi",
        )
        if result["kf"] != kf:
            raise ArithmeticError("density mismatch")
        p = result["p"]
        for key in cu.SITE_TABLES:
            phase, spin = solid.phases(f["r"], f["v" + key[2:]], p)
            _, fine = solid.phases(
                f["r"], f["v" + key[2:]], p[[0, len(p) // 2, -1]], n_grid=4000
            )
            result[key] = phase
            err = abs(np.sin(fine - spin[[0, len(p) // 2, -1]])).max()
            if err >= 1e-3:
                raise ArithmeticError(f"radial check failed: {err}")
            result["radial_" + key] = float(err)
            print(key, err, flush=True)
    return result


def run(fields, folder, mode):
    name = folder / mode
    if mode == "threshold":
        k, temps = np.arange(31) / 10, series.T
    else:
        k, temps = np.arange(1, 180, 2) / 20, series.T[[0, -1]]
    files = [
        fields,
        Path(__file__),
        cu.TF_COMPACT,
        loss.POLES,
        PREVIOUS / "tf32.csv",
        *(
            Path(x.__file__)
            for x in (
                solid,
                series,
                loss,
                cu,
                cu.real_space,
                cu.reciprocal,
                cu.closed_paths,
                cu.debye,
                cu.bend,
                cu.shells,
                cu.foil,
                loss.electron_gas,
                loss.many_pole,
            )
        ),
    ]
    sources = {p.name: sha(p) for p in files}
    if (
        sources["tf32.csv"]
        != json.loads((PREVIOUS / "tf32.json").read_text())["csv_sha256"]
    ):
        raise ValueError("changed frozen return")
    pars = physics(fields, k)
    np.savez_compressed(name.with_suffix(".npz"), **pars)
    xyz, shell = cu.shells.sites(8)
    phases = np.stack([pars[key][:, :13] for key in cu.SITE_TABLES], axis=1)
    p, decay = pars["p"], pars["core"] + pars["electronic"]
    site = np.where(shell == 0, 0, np.where(shell == 2, 1, 2))
    inputs = xyz, p, phases[:, site], decay
    if mode == "threshold":
        ref, _ = cu.inputs(cu.TF_COMPACT)
        for a, b in zip(inputs[1:], ref[1:], strict=True):
            np.testing.assert_allclose(a[-1], b[0], rtol=0, atol=1e-9)
    paths = cu.closed_paths.closed_paths_temperatures(
        *inputs, temperatures_K=temps, half_length_A=8, max_legs=6
    )
    print("paths complete", flush=True)
    full = cu.propagate_series(inputs, temps, "reciprocal")
    rows = []
    for t, path, result in zip(temps, paths, full, strict=True):
        np.testing.assert_array_equal(path["count"], cu.COUNT)
        np.testing.assert_array_equal(path["classes"], cu.CLASSES)
        chi = cu.shells.assemble(xyz, result, path)["chi"]
        inc = cu.bend.correction(t, p, phases, decay)
        rows.append(
            np.column_stack(
                (
                    np.full_like(k, t),
                    k,
                    result.single,
                    result.full,
                    chi,
                    inc,
                    chi + inc,
                    result.residual,
                )
            )
        )
    data = np.stack(rows)
    check = {}
    if mode == "threshold":
        old = np.loadtxt(PREVIOUS / "tf32.csv", delimiter=",", skiprows=1).reshape(
            10, 61, 8
        )
        errors = abs(data[:, -1] - old[:, 0])
        np.testing.assert_allclose(data[:, -1], old[:, 0], rtol=0, atol=1e-9)
        check["at_3"] = errors.max(axis=0).tolist()
    if not np.isfinite(data).all() or sources != {p.name: sha(p) for p in files}:
        raise ArithmeticError("nonfinite spectrum or sources changed")
    target = name.with_suffix(".csv")
    np.savetxt(
        target,
        np.vstack(rows),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv,single,full,chi,delta_chi,combined,residual",
    )
    check.update(
        sources=sources,
        radial={n: v for n, v in pars.items() if n.startswith("radial_")},
        phases=sha(name.with_suffix(".npz")),
        csv=sha(target),
        max_residual=float(data[:, :, -1].max()),
        mode=mode,
        channels=full[0].channels,
        count=cu.COUNT,
        classes=cu.CLASSES,
    )
    name.with_suffix(".json").write_text(
        json.dumps(check, allow_nan=False, indent=2) + "\n"
    )
    print(mode, check["max_residual"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fields", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("mode", choices=("threshold", "midpoints"))
    run(**vars(ap.parse_args()))
