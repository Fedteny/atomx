"""Radial extension of the fixed Ce(III) oxygen panel and a separate structural control."""

from __future__ import annotations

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
    ce_defect,
    ce_gwfast,
    ce_joint,
    ce_oxygen,
    ce_project,
    ce_speed,
    ce_structure,
    ce_vertex,
    transfer,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_oxygen.__file__).with_suffix(".json")


def identity():
    source = ce_oxygen.provenance()
    for p in (
        __file__,
        BASE,
        ce_bath.__file__,
        ce_defect.__file__,
        ce_defect.FILE,
        ce_gwfast.__file__,
        ce_structure.__file__,
        ce_speed.__file__,
        ce_efg.__file__,
        ce_efg.FACTS,
        ce_mg.__file__,
        ce_mg.FACTS,
    ):
        path = Path(p).resolve()
        key = str(path.relative_to(BASE.parents[2]))
        source["sha256"][key] = ce_structure.sha(path)
    return source


def control(basis, ion):
    """Ce only, full relaxed cell. No Mg and no transfer of the D2 acceleration."""
    t = perf_counter()
    shape, info = ce_defect.lattice(json.loads(ce_defect.FILE.read_bytes()), "Ce")
    g, r, initial = ce_joint._initial(shape, basis)
    gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
    correction, _, ghost = ce_oxygen._correction(gas, ref)
    cluster, _, pol = ce_bath.polarize(ref, shape, 0.75)
    field, _, active, host, _ = ce_oxygen._field(gas, cluster)
    orbs, bsp, diag = ion
    bands = {}
    for name, op in (("original", field), ("counterpoise", field - correction)):
        h = np.diag(diag) + ce_project.lift(op, orbs, bsp)
        bands[name] = ce_vertex._bands(cluster, active, orbs, bsp, h)
    return dict(
        geometry=info,
        initial=initial,
        bath=pol,
        ghost=ghost,
        host=host,
        reference=ce_joint._audit(cluster, ce_oxygen.AUX),
        bands=bands,
        wall_s=perf_counter() - t,
    )


def score(bands, obs, studies):
    out = transfer._score_pair(bands, obs)
    for label, study in studies.items():
        target = np.array([1e7 / study[k]["nm"] for k in ("5d1", "5d2")])
        err = bands[:2] - target
        out[label] = dict(
            observed_cm1=target.tolist(),
            relative=(err / target).tolist(),
            error_cm1=err.tolist(),
            spacing_error_cm1=float(err[1] - err[0]),
        )
    return out


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin two cores with single-threaded kernels")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    ctx = multiprocessing.get_context("spawn")
    baseline = json.loads(BASE.read_bytes())
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        high, test = [pool.submit(ce_gwfast.solve, n) for n in (120, 100)]
        delta = ce_speed.check_ion(test.result()[3], baseline["ion"])
        orbs, bsp, diag, report = high.result()
    print("ion", report["mae_cm1"], delta, flush=True)
    load.append(os.getloadavg()[0])
    ion = orbs, bsp, diag
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        jobs = {
            b: pool.submit(ce_oxygen.evaluate, b, ion)
            for b in reversed(ce_oxygen.BASIS)
        }
        other = {b: pool.submit(control, b, ion) for b in ce_joint.ORBITALS}
        results = {b: jobs[b].result()[0] for b in ce_oxygen.BASIS}
        controls = {b: j.result() for b, j in other.items()}
    obs = ce_vertex.score(report, db)
    studies = {"paterek": ce_efg.read(db), "zapadlik": ce_mg.read(db)}
    for panel in (results, controls):
        for row in panel.values():
            for pred in row["bands"].values():
                pred.update(score(pred["bands_cm1"], obs, studies))
    load.append(os.getloadavg()[0])
    if identity() != source:
        raise RuntimeError("source changed during measurement")
    return dict(
        source=source,
        ion=report,
        check_100=delta,
        results=results,
        controls=controls,
        studies=studies,
        wall_s=perf_counter() - t,
        load=load,
        load_ok=max(load) < 16,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        max_child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
