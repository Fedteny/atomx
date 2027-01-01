"""Fresh-process ABBA crossover for the high-resolution three-attachment panel.

Keep the full-rank ns=120 gas calculation in both arms. The base timing
includes fresh electronic states, worker lifetime and observational scoring.
"""

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_compensation,
    ce_ground,
    ce_gwfast,
    ce_project,
    ce_relax,
    ce_speed,
    ce_structure,
    ce_vertex,
    transfer,
)

BASIS = "def2-tzvp"
NS = 120
ORDER = ("serial", "tile", "tile", "serial")


def identity(method):
    src = ce_speed.identity()
    src.update(
        baseline="f914803b490520d852a0b61feebd0be9229e9a23", oxygen_basis=BASIS, ns=NS
    )
    files = [__file__, ce_compensation.__file__]
    if method == "tile":
        from docs.branch_physics import ce_tile

        files.append(ce_tile.__file__)
    for name in files:
        p = Path(name).resolve()
        src["sha256"][str(p.relative_to(Path(__file__).resolve().parents[2]))] = (
            ce_structure.sha(p)
        )
    return src


def calculate(method, db):
    if method == "tile":
        from docs.branch_physics import ce_tile

        ground = ce_tile.solve
        relax = ce_ground.shifts
    elif method == "serial":
        ground = ce_ground.solve
        relax = ce_relax.shifts
    else:
        raise ValueError("unregistered algorithm")
    source = identity(method)
    if (
        len(source["affinity"]) != 2
        or set(source["threads"].values()) != {"1"}
        or len(list(Path("/proc/self/task").iterdir())) != 1
    ):
        raise RuntimeError("require two CPUs and single-threaded libraries")
    return measure(method, db, source, identity, ground, relax, ce_gwfast.solve, (NS,))


def measure(method, db, source, fingerprint, ground, relax, gas_solver, gas_args):
    """Shared stopwatch boundary for freshly prepared gas and host arms."""
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        worker = pool.submit(gas_solver, *gas_args)
        gas, host, bath, gs = ground(reference=method == "serial", oxygen_basis=BASIS)
        host_s = perf_counter() - start
        print(method, "ground", host_s, flush=True)
        cg, active, field, proj, dress = ce_ground.project(gas, host)
        orbs, bsp, diag, ion = worker.result()
    joined = perf_counter() - start
    load.append(os.getloadavg()[0])
    h = np.diag(diag) + ce_project.lift(field, orbs, bsp)
    bands = ce_vertex._bands(host, active, orbs, bsp, h)
    diff, report = relax(gas, host, cg, active, orbs, bsp, h, bath=bath)
    energies = np.array(bands["bands_cm1"][:2]) + (diff[1:] - diff[0]) * HARTREE_CM1
    scores = transfer._score_pair(energies, ce_vertex.score(ion, db))
    elapsed = perf_counter() - start
    used = sum(os.times()[:4]) - sum(cpu[:4])
    load.append(os.getloadavg()[0])
    if source != fingerprint(method):
        raise RuntimeError("source changed during measurement")
    print(method, "end", elapsed, energies, flush=True)
    row = dict(
        source=source,
        method=method,
        ion=ion,
        ground=gs,
        projection=proj,
        hybridization=dress,
        mean_field=bands,
        relaxation=report,
        differential_Ha=diff.tolist(),
        relaxed_cm1=energies.tolist(),
        scores=scores,
        host_s=host_s,
        through_projection_s=joined,
        wall_s=elapsed,
        cpu_s=used,
        load=load,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return row, dict(
        dm=host.make_rdm1(), gas_dm=gas.make_rdm1(), hcore=host.get_hcore(), field=field
    )


def sample(i, db, directory):
    row, arrays = calculate(ORDER[i], db)
    with (directory / f"sample{i}.npz").open("xb") as out:
        np.savez(out, **arrays)
    ce_structure.dump(directory / f"sample{i}.json", row)


def combine(directory):
    rows = []
    for i, method in enumerate(ORDER):
        row = json.loads((directory / f"sample{i}.json").read_bytes())
        src = json.loads(json.dumps(identity(method)))
        # Affinity and actual source are required to match on the replay machine.
        if row["method"] != method or row["source"] != src:
            raise ArithmeticError("unmatched input or execution environment")
        with np.load(directory / f"sample{i}.npz") as data:
            if not rows:
                base = dict(data)
            row["error"] = ce_speed.compare(row, rows[0] if rows else row, data, base)
        rows.append(row)
    return dict(runs=rows, load_ok=max(max(x["load"]) for x in rows) < 16)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[3], combine(Path(sys.argv[2])))
    else:
        sample(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
