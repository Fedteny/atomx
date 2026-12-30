"""Predict Cu K from compact electronic tables only. No reference spectra."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_satellites as model
from scripts import tier2_cu_predict as cu

LOW = model.D / "low.json"
LOW_SHA = "e1ce732f9e4bbdf2c04cd4ec68133bf0bbd910c89f19c89a07dc8dfbc88be88e"


def inputs(low=LOW):
    if model.sha(low) != LOW_SHA:
        raise ValueError("threshold phase table changed")
    a = json.loads(low.read_text())
    if a["units"] != cu.TF_IDENTITY["units"]:
        raise ValueError("inconsistent units")
    b = cu._compact_tables(cu.TF_COMPACT)
    for name in (*cu.VECTORS, *cu.SITE_TABLES):
        key = "ip16_32_" + name
        np.testing.assert_allclose(a[name][-1], b[key][0], rtol=0, atol=1e-9)
        b[key] = np.concatenate([a[name][:-1], b[key]])
    k = b["ip16_32_k"]
    np.testing.assert_array_equal(k, np.arange(91) / 10)
    phases = np.stack([b["ip16_32_" + s] for s in cu.SITE_TABLES], axis=1)
    return cu.shells.electronic_inputs(b, 8, 12), phases


def sources():
    files = [Path(__file__), LOW, cu.TF_COMPACT, model.loss.POLES]
    files.extend(
        Path(m.__file__)
        for m in (
            model,
            model.sat,
            model.loss,
            cu,
            cu.bend,
            cu.closed_paths,
            cu.debye,
            cu.real_space,
            cu.reciprocal,
            cu.shells,
        )
    )
    return {p.name: model.sha(p) for p in files}


def predict(temperatures):
    t = np.asarray(temperatures)
    if (
        t.ndim != 1
        or not 1 <= t.size <= 10
        or t.dtype.kind not in "iuf"
        or not np.isfinite(t).all()
        or np.any(t < 0)
    ):
        raise ValueError("expected one to ten finite nonnegative temperatures")
    t = t.astype(float)
    sha = sources()
    electronic, phases = inputs()
    xyz, p, _, decay = electronic
    paths = cu.closed_paths.closed_paths_temperatures(
        *electronic, temperatures_K=t, half_length_A=8, max_legs=6
    )
    rows = cu.propagate_series(electronic, t, "reciprocal")
    base = []
    for temp, path, result in zip(t, paths, rows, strict=True):
        np.testing.assert_array_equal(path["count"], cu.COUNT)
        np.testing.assert_array_equal(path["classes"], cu.CLASSES)
        np.testing.assert_array_equal(result.k, p)
        if result.channels != 1929 or result.residual.max() > 1e-9:
            raise ArithmeticError("Cu K full return failed")
        chi = cu.shells.assemble(xyz, result, path)["chi"]
        base.append(chi + cu.bend.correction(temp, p, phases, decay))
    base = np.stack(base)
    kernel = model.kernel()
    chi, available = model.apply(base, kernel)
    if not np.isfinite(chi).all() or sources() != sha:
        raise ArithmeticError("nonfinite prediction or source changed")
    metadata = dict(
        sources=sha,
        model="Cu TF 32 poles + 60 bends + intrinsic point-hole satellites",
        grid="k in inverse angstroms, T in K, unweighted signed chi",
        theta_K=343,
        lmax=12,
        sites=177,
        half_length_A=8,
        shift_eV=0,
        step_eV=kernel.step_eV,
        mean_count=kernel.mean_count,
        overflow=kernel.overflow,
    )
    return dict(
        k=cu.GRID,
        k_input=np.arange(91) / 10,
        temperatures_K=t,
        chi=chi,
        available=available,
        chi_input=base,
        residual=np.stack([r.residual for r in rows]),
        metadata=json.dumps(metadata, allow_nan=False),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--temperatures", nargs="+", type=float, default=[293.0])
    args = ap.parse_args()
    if args.out.suffix != ".npz" or args.out.exists():
        ap.error("provide a new .npz output")
    np.savez_compressed(args.out, **predict(args.temperatures))
