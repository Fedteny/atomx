"""One same-knot Ce IV test of the mixed 8/9 Dirac spline representation.

The archived 9/9 result uses the same point nucleus, box, direct G0W0 and
physical cutoffs. The radial dimension and positive-kappa root rule change.
This is a representation test, not a speed comparison or a basis limit.
"""

import hashlib
import inspect
import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_CM1
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.numerics.bspline import basis
from docs.branch_physics import (
    ce,
    ce_gwfast,
    ce_ion,
    ce_joint,
    ce_precision,
    ce_structure,
    ce_vertex,
)

BASE = Path(ce_precision.__file__).with_suffix(".json")
NS = 120


def identity():
    src = ce_precision.identity()
    for file in (__file__, BASE, basis.__file__):
        f = Path(file).resolve()
        src["sha256"][str(f.relative_to(BASE.parents[2]))] = ce_structure.sha(f)
    src.update(
        baseline="f914803b490520d852a0b61feebd0be9229e9a23",
        kinetic_balance=True,
        radial_splines=NS,
    )
    for key in ("oxygen_A", "geometry_case", "oxygen_basis", "auxiliary_basis"):
        src.pop(key, None)
    return src


def setup():
    if inspect.signature(DFSolver).parameters["kinetic_balance"].default is not False:
        raise ValueError("historical solver convention changed")
    shells = [
        Subshell(n=n, kappa=k, occupation=2.0 * abs(k))
        for n, top in enumerate((0, 1, 2, 2, 1), 1)
        for ell in range(top + 1)
        for k in (ell, -ell - 1)
        if k
    ]
    return DFSolver(
        Z=58,
        subshells=shells,
        ns=NS,
        ks=9,
        starting_potential="tfda",
        nuclear="point",
        kinetic_balance=True,
    )


def _snapshot(core):
    bd = core._bsp_data
    dims = {key: bd[key] for key in ("ns", "nsp", "nsq", "ksp", "ksq")}
    if tuple(dims.values()) != (120, 119, 120, 8, 9):
        raise ArithmeticError("wrong component representation")
    mesh = {
        k: hashlib.sha256(np.asarray(bd[k]).tobytes()).hexdigest()
        for k in ("t", "tp", "gr", "grw")
    }
    h = hashlib.sha256(repr((dims, mesh)).encode())
    orbs = core.orbitals_by_subshell()
    for sh in core.subshells:
        h.update(
            repr(
                (sh.n, sh.kappa, sh.occupation, core.orbital_energies[sh.label])
            ).encode()
        )
        for c in orbs[sh.n, sh.kappa][:2]:
            h.update(c.tobytes())
    return f"CeV:Xe:point:DC:ns=120:ks=9:KB=8/9:{h.hexdigest()}", dims, mesh


def _solve():
    t = perf_counter()
    core = setup().solve()
    if not core.converged:
        raise ArithmeticError("Xe-like Ce V not converged")
    name, dims, mesh = _snapshot(core)
    t1 = perf_counter()
    _, models, stats = ce_gwfast._poles(core, name)
    t2 = perf_counter()
    states = []
    for k in ce.KEYS:
        model = models[k]
        e = model.reference_energy_Ha
        root = model.solve_dyson((e - 0.3, e + 0.1))
        if not (0 < root.residue <= 1 and abs(root.residual_Ha) < 1e-10):
            raise ArithmeticError("unresolved attachment")
        states.append(
            dict(
                key=list(k),
                reference_Ha=e,
                on_shell_Ha=e + model.evaluate(e),
                energy_Ha=root.energy_Ha,
                shift_Ha=root.shift_Ha,
                residue=root.residue,
                residual_Ha=root.residual_Ha,
                poles=len(model.poles_Ha),
            )
        )
    levels = np.array([s["energy_Ha"] for s in states])
    if not (np.diff(levels) > 0).all():
        raise ArithmeticError("Ce IV state ordering changed")
    return dict(
        ns=NS,
        lmax=ce_joint.LMAX,
        cutoff_Ha=ce_joint.CUTOFF_HA,
        reference=name,
        dimensions=dims,
        mesh_sha256=mesh,
        core_Ha=core.total_energy,
        core_residual=core.residual,
        core_iterations=core.iterations,
        states=states,
        splittings_cm1=(np.diff(levels)[::2] * HARTREE_CM1).tolist(),
        **stats,
        **ce_ion._score(levels),
        timing=dict(
            core_s=t1 - t, gw_s=t2 - t1, roots_and_scoring_s=perf_counter() - t2
        ),
    )


def compare(ion, base, db):
    if any(ion[k] != base[k] for k in ("ns", "lmax", "cutoff_Ha")):
        raise ValueError("changed cutoff or box resolution")
    obs = ce_vertex.score(ion, db)
    ce_vertex.score(base, db)
    states = []
    for k, a, b in zip(ce.KEYS, ion["states"], base["states"], strict=True):
        if a["key"] != list(k) or b["key"] != list(k):
            raise ValueError("incompatible state assignment")
        states.append(
            dict(
                key=list(k),
                **{
                    s: a[s] - b[s]
                    for s in (
                        "reference_Ha",
                        "on_shell_Ha",
                        "energy_Ha",
                        "shift_Ha",
                        "residue",
                        "poles",
                    )
                },
            )
        )
    lines = {}
    for key, pred in ion["lines"].items():
        prior = base["lines"][key]
        lines[key] = dict(
            observed_cm1=obs["asd-ce-3-" + key],
            change_cm1=pred["theory_cm1"] - prior["theory_cm1"],
            absolute_error_change_cm1=abs(pred["error_cm1"]) - abs(prior["error_cm1"]),
        )
    return dict(
        states=states,
        lines=lines,
        core_Ha=ion["core_Ha"] - base["core_Ha"],
        mae_cm1=ion["mae_cm1"] - base["mae_cm1"],
        splittings_cm1=np.subtract(
            ion["splittings_cm1"], base["splittings_cm1"]
        ).tolist(),
    )


def run(db):
    src = identity()
    if len(src["affinity"]) != 1 or set(src["threads"].values()) != {"1"}:
        raise ValueError("pin one core and single-thread libraries")
    baseline = json.loads(BASE.read_bytes())["ion"]
    if (NS, ce_joint.LMAX, ce_joint.CUTOFF_HA) != (120, 20, 3200.0):
        raise ValueError("only the registered ns120 gas case is supported")
    t, cpu = perf_counter(), process_time()
    load = [os.getloadavg()[0]]
    ion = _solve()
    delta = compare(ion, baseline, db)
    load.append(os.getloadavg()[0])
    if identity() != src:
        raise RuntimeError("changed inputs")
    return dict(
        source=src,
        baseline=baseline,
        ion=ion,
        delta=delta,
        load=load,
        load_ok=max(load) < 16,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
