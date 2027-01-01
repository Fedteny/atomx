"""Separate the Ce(III) periodic bond-valence geometry from the electronic model."""

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_bath,
    ce_compensation,
    ce_defect,
    ce_gwfast,
    ce_host,
    ce_joint,
    ce_multid,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_speed,
    ce_structure,
    ce_valence,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

FILE = Path(ce_valence.__file__).with_suffix(".json")


def identity():
    data = ce_multid.identity()
    data.update(geometry_case="Ce constrained", screened_basis=None)
    data.pop("oxygen_A")
    for f in (
        __file__,
        ce_valence.__file__,
        ce_multid.__file__,
        ce_compensation.__file__,
        FILE,
    ):
        p = Path(f).resolve()
        data["sha256"][str(p.relative_to(FILE.parents[2]))] = ce_structure.sha(p)
    return data


def compute(basis, ion):
    t = perf_counter()
    site = ce_valence.checked(json.loads(FILE.read_bytes()))
    shape, meta = ce_defect.lattice(site, "Ce")
    meta["max_tangent_force_eV_A"] = meta.pop("max_force_eV_A")
    g, r, initial = ce_joint._initial(shape, basis)
    r.mol.max_memory = 4200
    gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
    del g, r
    ghost, _, _ = ce_oxygen._ghost(gas, ref)
    cluster, _, pol = ce_bath.polarize(ref, shape, 0.75)
    channels = ce_multid._channels(gas, ce_project.project(gas, cluster)[0])
    empty, gref = ce_multid._endpoint(gas, ghost, channels, None, False)
    host, cref = ce_multid._endpoint(gas, cluster, channels, None, False)
    orbs, bsp, diag = ion
    bands = {}
    for name, (h, c, _) in host.items():
        if name not in empty:
            raise ArithmeticError("unmatched ghost basis")
        op = h - empty[name][0]
        target = np.diag(diag) + ce_project.lift(op, orbs, bsp)
        bands[name] = dict(
            ce_vertex._bands(cluster, c, orbs, bsp, target),
            increment_cm1=ce_host._summary(op),
        )
    print(basis, {k: r["bands_cm1"][:2] for k, r in bands.items()}, flush=True)
    return dict(
        geometry=meta,
        initial=initial,
        polarization=pol,
        gas=ce_joint._audit(gas, ce_oxygen.AUX),
        cluster=cref,
        ghost=gref,
        bands=bands,
        wall_s=perf_counter() - t,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("require two single-thread workers")
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        orbs, bsp, diag, report = pool.submit(ce_gwfast.solve, 120).result()
        check = ce_speed.check_ion(
            report, json.loads(ce_multid.BASE.read_bytes())["ion"]
        )
        load.append(os.getloadavg()[0])
        jobs = {
            b: pool.submit(compute, b, (orbs, bsp, diag))
            for b in reversed(ce_oxygen.BASIS)
        }
        rows = {b: jobs[b].result() for b in ce_oxygen.BASIS}
    obs = ce_vertex.score(report, db)
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    for row in rows.values():
        for pred in row["bands"].values():
            pred.update(ce_precision.score(pred["bands_cm1"], obs, studies))
    load.append(os.getloadavg()[0])
    if source != identity():
        raise RuntimeError("model changed during calculation")
    return dict(
        source=source,
        ion=report,
        check_ion=check,
        results=rows,
        studies=studies,
        load=load,
        load_ok=max(load) < 16,
        wall_s=perf_counter() - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
