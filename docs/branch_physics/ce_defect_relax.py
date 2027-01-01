"""Fixed-cell periodic Ce:YAG defects under free and coherent boundary conditions.

Use the project Python to prepare inputs. Run 'relax' in a separate CHGNet
environment. Model sees elements only, no charge labels or optical data.
The 160-site conventional cell contains one Ce defect (1/24 Y sites).
"""

from __future__ import annotations

import json
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.distance import cdist

from docs.branch_physics import ce_structure as base

BASE = "804cc0e58c75b2eee9ca5e0d091a027a3c4eac13"
CASES = ("efg", "free", "y", "z", "mixed", "antisite_a", "antisite_b")
D2_CASES = ("efg", "free", "y", "z")
PARENT = Path(base.__file__).with_suffix(".json")


def setup(key):
    from docs.branch_physics import ce_strain as model

    if key not in CASES:
        raise ValueError("unregistered site or film variant")
    if key == "efg":
        shape, meta = model.ce_outer.structure("paterek")
        swap = None
    else:
        shape, meta, swap = model.geometry(key)
    normal, count = model.NORMALS.get(key, (None, 1))
    f = np.eye(3) if normal is None else model.clamped(meta["cell_A"], normal)
    return shape, meta, f, swap, normal, count


def inputs(key):
    from docs.branch_physics import ce_strain as model

    shape, meta, f, swap, normal, count = setup(key)
    a, sites, q, old, _, _ = shape
    center = int(np.argmin(np.linalg.norm(sites, axis=1)))
    d = cdist(old, sites)
    ids = d.argmin(axis=1)
    if not (d.min(axis=1).max() < 1e-9 and len(set(ids)) == 22 and center < 24):
        raise ValueError("unmatched periodic neighborhood")
    symbols = base.SPECIES.copy()
    symbols[center] = "Ce"
    for i, symbol in zip(ids[8:], model.cations(shape, swap), strict=True):
        symbols[i] = symbol
    pos = meta["cell_A"] * (sites / a) @ f.T
    return dict(
        key=key,
        meta=meta,
        normal=normal,
        multiplicity=count,
        center=center,
        symbols=symbols,
        cell_A=(meta["cell_A"] * f.T).tolist(),
        positions_A=pos.tolist(),
        region=ids.tolist(),
        d2_axes=model.ce_modes._AXES.tolist() if key in D2_CASES else None,
    )


def symmetrize(case, x):
    """Remove only optimizer roundoff in complete D2 orbits. Audit all forces after."""
    axes = case["d2_axes"]
    if axes is None:
        return x.copy()
    cell = np.array(case["cell_A"])
    ref = np.array(case["positions_A"])
    symbols = np.array(case["symbols"])
    delta = x - ref
    out = delta.copy()
    for axis in axes:
        rot = 2 * np.outer(axis, axis) - np.eye(3)
        d = (ref @ rot)[:, None, :] - ref
        q = d @ np.linalg.inv(cell)
        dist = np.linalg.norm(q - np.rint(q), axis=2)
        idx = dist.argmin(axis=1)
        if not (
            len(set(idx)) == len(x)
            and dist.min(axis=1).max() < 1e-11
            and np.array_equal(symbols, symbols[idx])
        ):
            raise ValueError("broken periodic site orbit")
        out += delta[idx] @ rot
    return ref + out / 4


def prepare():
    return dict(
        baseline=BASE, cases={k: inputs(k) for k in CASES}, sha256=base.sha(__file__)
    )


def validate(row, case):
    x = np.asarray(row["positions_A"])
    force = np.asarray(row["forces_eV_A"])
    e0, e = row["initial_eV"], row["final_eV"]
    if not (
        x.shape == force.shape == (160, 3)
        and np.isfinite(x).all()
        and np.isfinite(force).all()
        and e <= e0
        and np.isfinite([e, e0]).all()
        and np.linalg.norm(force, axis=1).max() < base.FMAX
        and np.linalg.norm(x - symmetrize(case, x)) < 1e-10
        and row["key"] == case["key"]
    ):
        raise ValueError("wrong cell, nonstationary structure or invalid forces")
    return x


def optimize(model, case):
    from ase import Atoms
    from ase.optimize import LBFGS
    from chgnet.model import CHGNetCalculator

    start = perf_counter()
    m = Atoms(
        case["symbols"], positions=case["positions_A"], cell=case["cell_A"], pbc=True
    )
    m.calc = CHGNetCalculator(model=model, use_device="cpu")
    initial = m.get_forces()
    e0 = m.get_potential_energy()
    opt = LBFGS(m, logfile=None, maxstep=0.1)
    if not opt.run(fmax=base.FMAX, steps=200):
        raise ArithmeticError("periodic relaxation failed")
    raw = m.positions.copy()
    m.set_positions(symmetrize(case, raw))
    forces = m.get_forces()
    sym = float(np.linalg.norm(m.positions - raw, axis=1).max())
    if sym > 1e-3:
        raise ArithmeticError("optimizer has broken the site symmetry")
    result = dict(
        key=case["key"],
        positions_A=m.positions.tolist(),
        forces_eV_A=forces.tolist(),
        initial_eV=float(e0),
        final_eV=float(m.get_potential_energy()),
        initial_max_force_eV_A=float(np.linalg.norm(initial, axis=1).max()),
        symmetry_cleanup_A=sym,
        cycles=opt.nsteps,
        wall_s=perf_counter() - start,
    )
    validate(result, case)
    return result


def relax(source, folder):
    import chgnet
    import torch
    from chgnet.model import CHGNet

    t, cpu = perf_counter(), process_time()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    ref = json.loads(PARENT.read_bytes())["source"]
    path = Path(chgnet.__file__).resolve().parent / "pretrained" / base.MODEL
    (weights,) = path.glob("*.pth.tar")
    versions = {k: version(k) for k in ref["versions"]}
    if base.sha(weights) != ref["weights_sha256"] or versions != ref["versions"]:
        raise ValueError(
            f"require the original CHGNet weights and environment: {versions}"
        )
    data = json.loads(source.read_bytes())
    if data["sha256"] != base.sha(__file__) or set(data["cases"]) != set(CASES):
        raise ValueError("mismatched structure inputs")
    info = dict(
        versions=versions,
        model=base.MODEL,
        sha256=base.sha(__file__),
        weights_sha256=base.sha(weights),
        input_sha256=base.sha(source),
        fmax=base.FMAX,
        affinity=sorted(os.sched_getaffinity(0)),
        baseline=BASE,
    )
    model = CHGNet.load(model_name=base.MODEL, use_device="cpu")
    for key in CASES:
        row = optimize(model, data["cases"][key])
        base.dump(folder / f"{key}.json", dict(row, source=info))
        print(
            key,
            row["cycles"],
            row["wall_s"],
            row["symmetry_cleanup_A"],
            np.linalg.norm(row["forces_eV_A"], axis=1).max(),
            flush=True,
        )
    if (
        base.sha(__file__) != info["sha256"]
        or base.sha(source) != info["input_sha256"]
        or base.sha(weights) != info["weights_sha256"]
    ):
        raise RuntimeError("structural source changed")
    base.dump(
        folder / "clock.json",
        dict(
            source=info,
            wall_s=perf_counter() - t,
            cpu_s=process_time() - cpu,
            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    mode, path, *rest = sys.argv[1:]
    if mode == "prepare":
        base.dump(path, prepare())
    elif mode == "relax":
        relax(Path(path), Path(rest[0]))
    else:
        raise ValueError("use prepare or relax")
