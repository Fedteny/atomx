"""Fixed-cell structural controls under simultaneous first-shell bond valences.

These empirical geometric constraints do not directly constrain electronic
populations. Start from the unconstrained stationary CHGNet structures. Hold
the periodic image and oxygen membership of each coordination sphere fixed.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from docs.branch_physics import ce_structure as parent

FILE = Path(parent.__file__).with_suffix(".json")
CASES = ("Ce", "octahedral", "tetrahedral")
# Gagné & Hawthorne (2015) Table 4, (R0 in angstrom, B in angstrom).
DOI = "10.1107/S2052520615016297"
PARAM = {"Ce3": (2.114, 0.389), "Ce4": (2.046, 0.416), "Mg2": (1.608, 0.443)}


class Sums:
    def __init__(self, case, initial):
        if case not in CASES:
            raise ValueError("need the single Ce site or a compensated pair")
        self.box = initial["cell_A"]
        xyz = np.array(initial["positions_A"])
        self.bonds = []
        symbols = parent.species(initial, case)
        ions = (
            [("Ce3", 8)]
            if case == "Ce"
            else [("Ce4", 8), ("Mg2", 6 if case == "octahedral" else 4)]
        )
        oxy = np.flatnonzero(np.array(symbols) == "O")
        for name, n in ions:
            if symbols.count(name[:-1]) != 1:
                raise ValueError("ambiguous defect")
            i = symbols.index(name[:-1])
            dx = xyz[oxy] - xyz[i]
            shift = np.rint(dx / self.box) * self.box
            r = np.linalg.norm(dx - shift, axis=1)
            order = np.argsort(r)
            if r[order[n]] - r[order[n - 1]] < 0.5:
                raise ValueError("ambiguous first coordination sphere")
            idx = order[:n]
            self.bonds.append((name, i, oxy[idx], shift[idx]))
        self.target = np.array([int(a[-1]) for a, *_ in self.bonds])

    def evaluate(self, x):
        val = []
        jac = np.zeros((len(self.bonds), *x.shape))
        for k, (name, i, j, offset) in enumerate(self.bonds):
            r0, b = PARAM[name]
            dx = x[j] - x[i] - offset
            r = np.linalg.norm(dx, axis=1)
            if not np.all(r > 0):
                raise ValueError("invalid distance")
            v = np.exp((r0 - r) / b)
            val.append(v.sum())
            jac[k, j] = -(v / (r * b))[:, None] * dx
            jac[k, i] = -jac[k, j].sum(axis=0)
        return np.array(val), jac.reshape(len(val), -1)

    def audit(self, x):
        for _, i, j, offset in self.bonds:
            dx = x[64:] - x[i]
            disp = np.rint(dx / self.box) * self.box
            order = np.argsort(np.linalg.norm(dx - disp, axis=1))[: len(j)]
            if set(64 + order) != set(j) or not np.array_equal(disp[j - 64], offset):
                raise ArithmeticError("ligand or periodic image changed")
        return self.evaluate(x)[0]

    def adjust_positions(self, atoms, new):
        for _ in range(16):
            y, j = self.evaluate(new)
            if np.max(abs(y - self.target)) < 1e-11:
                return
            new -= (j.T @ np.linalg.solve(j @ j.T, y - self.target)).reshape(new.shape)
        raise ArithmeticError("bond valence projection failed")

    def project(self, x, f):
        _, j = self.evaluate(x)
        multiplier = np.linalg.solve(j @ j.T, j @ f.ravel())
        return f - (j.T @ multiplier).reshape(f.shape), multiplier

    def adjust_forces(self, atoms, forces):
        forces[:] = self.project(atoms.positions, forces)[0]

    def get_removed_dof(self, atoms):
        return len(self.bonds)


def relax():
    import chgnet
    import torch
    from ase import Atoms
    from ase.optimize import LBFGS
    from chgnet.model import CHGNet, CHGNetCalculator

    start, cpu = perf_counter(), process_time()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    data = json.loads(FILE.read_bytes())
    versions = {k: version(k) for k in data["source"]["versions"]}
    base = Path(chgnet.__file__).resolve().parent / "pretrained" / parent.MODEL
    (weights,) = base.glob("*.pth.tar")
    if (
        parent.sha(weights) != data["source"]["weights_sha256"]
        or versions != data["source"]["versions"]
    ):
        raise ValueError("require the original force model and environment")
    model = CHGNet.load(use_device="cpu", model_name=parent.MODEL)
    source = dict(
        doi=DOI,
        locator="Table 4",
        parameters_A=PARAM,
        versions=versions,
        model=parent.MODEL,
        weights_sha256=parent.sha(weights),
        parent_sha256=parent.sha(FILE),
        sha256=parent.sha(__file__),
    )
    results = {}
    initial = data["initial"]
    for name in CASES:
        t = perf_counter()
        origin = data["structures"][name]
        a = Atoms(
            origin["symbols"],
            positions=origin["positions_A"],
            cell=np.eye(3) * initial["cell_A"],
            pbc=True,
        )
        a.calc = CHGNetCalculator(model=model, use_device="cpu")
        constraint = Sums(name, initial)
        unconstrained = constraint.audit(a.positions)
        a.set_constraint(constraint)
        a.set_positions(a.positions.copy())
        before = a.get_potential_energy()
        opt = LBFGS(a, logfile=None, maxstep=0.05)
        if not opt.run(fmax=parent.FMAX, steps=100):
            raise ArithmeticError("tangential force did not converge")
        energy = a.get_potential_energy()
        raw = a.get_forces(apply_constraint=False)
        forces, lm = constraint.project(a.positions, raw)
        y = constraint.audit(a.positions)
        if not (
            np.max(abs(y - constraint.target)) < 1e-10
            and np.max(np.linalg.norm(forces, axis=1)) < parent.FMAX
            and energy <= before
        ):
            raise ArithmeticError("nonstationary constrained structure")
        results[name] = dict(
            symbols=origin["symbols"],
            positions_A=a.positions.tolist(),
            forces_eV_A=forces.tolist(),
            physical_forces_eV_A=raw.tolist(),
            multipliers_eV=lm.tolist(),
            initial_eV=float(before),
            final_eV=float(energy),
            cost_eV=float(energy - origin["final_eV"]),
            start_valence=unconstrained.tolist(),
            valence=y.tolist(),
            cycles=opt.nsteps,
            wall_s=perf_counter() - t,
        )
        print(
            name, unconstrained, y, energy - origin["final_eV"], opt.nsteps, flush=True
        )
    if source["sha256"] != parent.sha(__file__) or source[
        "parent_sha256"
    ] != parent.sha(FILE):
        raise RuntimeError("inputs changed")
    return dict(
        source=source,
        structures=results,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
    )


def checked(data):
    """Return a lattice input only after validating projected and physical forces."""
    original = json.loads(FILE.read_bytes())
    s = data["source"]
    if (
        s["sha256"] != parent.sha(__file__)
        or s["parent_sha256"] != parent.sha(FILE)
        or s["weights_sha256"] != original["source"]["weights_sha256"]
        or s["doi"] != DOI
        or s["parameters_A"] != {k: list(v) for k, v in PARAM.items()}
        or set(data["structures"]) != set(CASES)
    ):
        raise ValueError("incompatible structural constraint")
    for name, row in data["structures"].items():
        cc = Sums(name, original["initial"])
        x = np.asarray(row["positions_A"])
        f, lm = cc.project(x, np.asarray(row["physical_forces_eV_A"]))
        y = cc.audit(x)
        if not (
            np.max(abs(y - cc.target)) < 1e-10
            and np.max(abs(y - row["valence"])) < 1e-10
            and np.max(abs(f - row["forces_eV_A"])) < 1e-10
            and np.max(abs(lm - row["multipliers_eV"])) < 1e-10
            and np.linalg.norm(f, axis=1).max() < parent.FMAX
        ):
            raise ValueError("nonstationary constrained input")
    return dict(original, structures=data["structures"])


if __name__ == "__main__":
    import sys

    parent.dump(sys.argv[1], relax())
