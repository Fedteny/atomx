"""One 5% grid refinement with the same full Ce f,d and oxygen endpoints."""

import hashlib
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from atomx.methods.dirac_fock import DFSolver
from docs.branch_physics import (
    ce,
    ce_angles,
    ce_balance,
    ce_fd,
    ce_gwfast,
    ce_host,
    ce_ion,
    ce_joint,
    ce_modes,
    ce_multid,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_structure,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

NS = 126
BASIS = "def2-qzvp"


def identity():
    s = ce_fd.identity()
    s.update(radial_splines=NS, oxygen_basis=BASIS, scalar_f_shell_counts=[3])
    for name in (__file__, ce_fd.__file__, ce_balance.__file__):
        path = Path(name).resolve()
        s["sha256"][str(path.relative_to(ce_fd.BASE.parents[2]))] = ce_structure.sha(
            path
        )
    return s


def atomic():
    t = perf_counter()
    solver = DFSolver(
        Z=58,
        subshells=ce_balance.setup().subshells,
        ns=NS,
        ks=9,
        kinetic_balance=False,
        starting_potential="tfda",
        nuclear="point",
    )
    core = solver.solve()
    if not core.converged:
        raise ArithmeticError("Ce V ground state failed")
    grid = solver.bsp_data
    if (grid["nsp"], grid["nsq"], grid["ksp"], grid["ksq"]) != (NS, NS, 9, 9):
        raise ValueError("changed radial spaces")
    h = hashlib.sha256()
    for k in ("t", "tp", "gr", "grw"):
        h.update(np.asarray(grid[k]).tobytes())
    orb = core.orbitals_by_subshell()
    for sh in core.subshells:
        h.update(
            repr(
                (sh.n, sh.kappa, sh.occupation, core.orbital_energies[sh.label])
            ).encode()
        )
        for x in orb[sh.n, sh.kappa][:2]:
            h.update(x.tobytes())
    tag = f"CeV:Xe:point:DC:ns={NS}:ks=9:{h.hexdigest()}"
    t1 = perf_counter()
    orbitals, models, stats = ce_gwfast._poles(core, tag)
    states = []
    for k in ce.KEYS:
        model = models[k]
        e = model.reference_energy_Ha
        root = model.solve_dyson((e - 0.3, e + 0.1))
        if not (abs(root.residual_Ha) < 1e-10 and 0 < root.residue <= 1):
            raise ArithmeticError("unresolved Dyson pole")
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
    levels = np.array([x["energy_Ha"] for x in states])
    if not np.all(np.diff(levels) > 0):
        raise ArithmeticError("root order changed")
    diag = np.repeat(levels - levels[0], [2 * abs(k) for _, k in ce.KEYS])
    report = dict(
        ns=NS,
        lmax=ce_joint.LMAX,
        cutoff_Ha=ce_joint.CUTOFF_HA,
        reference=tag,
        core_Ha=core.total_energy,
        core_iterations=core.iterations,
        core_residual=core.residual,
        states=states,
        splittings_cm1=(np.diff(levels)[::2] * HARTREE_CM1).tolist(),
        **stats,
        **ce_ion._score(levels),
        core_s=t1 - t,
        wall_s=perf_counter() - t,
    )
    print(
        "atomic",
        report["mae_cm1"],
        stats["pole_slots"],
        max(stats["ph_dimensions"]),
        flush=True,
    )
    return orbitals, grid, diag, report


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin two cores and single-threaded libraries")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        ion = pool.submit(atomic)
        shape = ce_angles.geometry("B_dir")
        g, r, _ = ce_joint._initial(shape, BASIS)
        r.mol.max_memory = 4200
        gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
        del g, r
        ghost, _, _ = ce_oxygen._ghost(gas, ref)
        cluster, _, pol = ce_modes.polarize(ref, 0.75, geometry=shape)
        cg = ce_project.project(gas, cluster)[0]
        fs, _ = ce_fd.higher_f(gas, cg)
        shells = [d for d, _ in ce_multid._channels(gas, cg)] + fs
        gl, gr = ce_fd.endpoint(gas, ghost, shells)
        cl, cr = ce_fd.endpoint(gas, cluster, shells)
        orbs, bsp, diag, report = ion.result()
    h, active, _ = cl["f3d3"]
    delta = h - gl["f3d3"][0]
    target = np.diag(diag) + ce_project.lift(delta, orbs, bsp)
    pred = ce_vertex._bands(cluster, active, orbs, bsp, target)
    obs = ce_vertex.score(report, db)
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    pred.update(ce_precision.score(pred["bands_cm1"], obs, studies))
    load.append(os.getloadavg()[0])
    if source != identity():
        raise RuntimeError("source changed")
    print("optical", pred["bands_cm1"][:2], flush=True)
    return dict(
        source=source,
        ion=report,
        cluster=cr,
        ghost=gr,
        polarization=pol,
        increment_cm1=ce_host._summary(delta),
        bands=pred,
        studies=studies,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
