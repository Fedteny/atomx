"""Counterfactual Ce3+ geometries at fixed first-shell bond valence.

Use only the existing Ce3+–O parameters and the exact same pre-trained force
model. A geometric constraint cannot enforce the electronic oxidation state.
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

from docs.branch_physics import ce_defect_relax as relax
from docs.branch_physics import ce_structure as base
from docs.branch_physics import ce_valence


class Cage(ce_valence.Sums):
    """Original site/image labels in a sheared cell. No automatic rebonding."""

    def __init__(self, case):
        self.inv = np.linalg.inv(case["cell_A"])
        self.cell = np.array(case["cell_A"])
        self.bonds = [
            ("Ce3", case["center"], np.array(case["region"][:8]), np.zeros((8, 3)))
        ]
        self.target = np.array([3.0])

    def audit(self, x):
        _, i, j, _ = self.bonds[0]
        vec = x[64:] - x[i]
        shift = np.rint(vec @ self.inv)
        r = np.linalg.norm(vec - shift @ self.cell, axis=1)
        if not (set(np.argsort(r)[:8] + 64) == set(j) and np.all(shift[j - 64] == 0)):
            raise ValueError("first shell or periodic image changed")
        return self.evaluate(x)[0]


def checked(case, row):
    x = relax.validate(row, case)
    model = Cage(case)
    valence = model.audit(x)[0]
    tangent, lm = model.project(x, np.array(row["physical_forces_eV_A"]))
    if not (
        abs(valence - 3) < 1e-10
        and abs(valence - row["valence"]) < 1e-10
        and np.linalg.norm(tangent - row["forces_eV_A"]) < 1e-10
        and abs(lm[0] - row["lambda_eV"]) < 1e-10
    ):
        raise ValueError("invalid Ce(III) tangent or valence")
    return x


def optimize(model, case, raw):
    from ase import Atoms
    from ase.optimize import LBFGS
    from chgnet.model import CHGNetCalculator

    begin = perf_counter()
    x = relax.validate(raw, case)
    m = Atoms(case["symbols"], positions=x, cell=case["cell_A"], pbc=True)
    m.calc = CHGNetCalculator(model=model, use_device="cpu")
    constraint = Cage(case)
    initial = constraint.audit(x)[0]
    m.set_constraint(constraint)
    m.set_positions(x.copy())
    e0 = m.get_potential_energy()
    f0 = m.get_forces()
    opt = LBFGS(m, logfile=None, maxstep=0.05)
    if not opt.run(fmax=base.FMAX, steps=150):
        raise ArithmeticError("constrained periodic optimization failed")
    raw_x = m.positions.copy()
    m.set_positions(relax.symmetrize(case, raw_x))
    sym = float(np.linalg.norm(m.positions - raw_x, axis=1).max())
    if sym > 1e-3:
        raise ArithmeticError("optimizer broke site symmetry")
    physical = m.get_forces(apply_constraint=False)
    forces, lm = constraint.project(m.positions, physical)
    row = dict(
        key=case["key"],
        positions_A=m.positions.tolist(),
        physical_forces_eV_A=physical.tolist(),
        forces_eV_A=forces.tolist(),
        lambda_eV=float(lm[0]),
        initial_valence=float(initial),
        valence=float(constraint.audit(m.positions)[0]),
        initial_eV=float(e0),
        final_eV=float(m.get_potential_energy()),
        initial_max_force_eV_A=float(np.linalg.norm(f0, axis=1).max()),
        symmetry_cleanup_A=sym,
        cycles=opt.nsteps,
        wall_s=perf_counter() - begin,
    )
    checked(case, row)
    return row


def run(folder, keys):
    import chgnet
    import torch
    from chgnet.model import CHGNet

    t, cpu = perf_counter(), process_time()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    data = json.loads((folder / "input.json").read_bytes())
    ref = json.loads(relax.PARENT.read_bytes())["source"]
    path = Path(chgnet.__file__).resolve().parent / "pretrained" / base.MODEL
    (weights,) = path.glob("*.pth.tar")
    versions = {k: version(k) for k in ref["versions"]}
    if not (
        versions == ref["versions"]
        and base.sha(weights) == ref["weights_sha256"]
        and data["sha256"] == base.sha(relax.__file__)
        and set(keys) <= set(relax.CASES)
        and len(set(keys)) == len(keys)
    ):
        raise ValueError("changed force source or study design")
    model = CHGNet.load(model_name=base.MODEL, use_device="cpu")
    dest = folder / "ce3"
    if not (dest / "input.json").exists():
        base.dump(dest / "input.json", data)
    info = dict(
        doi=ce_valence.DOI,
        locator="Table 4",
        parameters_A=ce_valence.PARAM["Ce3"],
        code_sha256=base.sha(__file__),
        sums_sha256=base.sha(ce_valence.__file__),
    )
    for key in keys:
        src = folder / "cells" / f"{key}.json"
        raw = json.loads(src.read_bytes())
        s = raw.pop("source")
        if not (
            s["versions"] == versions
            and s["weights_sha256"] == base.sha(weights)
            and s["input_sha256"] == base.sha(dest / "input.json")
            and s["sha256"] == base.sha(relax.__file__)
        ):
            raise ValueError("changed unconstrained parent")
        row = optimize(model, data["cases"][key], raw)
        base.dump(
            dest / "cells" / f"{key}.json",
            dict(row, source=s, constraint=info, parent_sha256=base.sha(src)),
        )
        print(
            key,
            row["initial_valence"],
            row["cycles"],
            row["wall_s"],
            np.linalg.norm(row["forces_eV_A"], axis=1).max(),
            flush=True,
        )
    if info["code_sha256"] != base.sha(__file__):
        raise RuntimeError("changed constraint source")
    base.dump(
        dest / "cells" / f"clock_{keys[0]}.json",
        dict(
            keys=keys,
            source=info,
            wall_s=perf_counter() - t,
            cpu_s=process_time() - cpu,
            affinity=sorted(os.sched_getaffinity(0)),
            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] or list(relax.CASES))
