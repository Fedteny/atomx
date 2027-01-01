"""Matched full-pole gas and joint O-shell crossover including both grounds.

Warm compiler caches. Fresh ground states, outer ions, projections, Dyson
roots and database scoring on each run. Six pinned CPUs for the entire tree.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_environment,
    ce_interion,
    ce_ionpanel,
    ce_lanes,
    ce_outer,
    ce_outer_clock,
    ce_precision,
    ce_quickfield,
    ce_rankfast,
    ce_shells,
    ce_structure,
    ce_twin,
)

ORDER = ("reference", "pipeline", "pipeline", "reference")
BASIS = ce_outer_clock.BASIS


def source():
    s = ce_ionpanel.identity()
    s["baseline"] = "72cb5c2b9801b204cbfbbddb356d4a8f1712460d"
    for f in (
        __file__,
        ce_twin.__file__,
        ce_lanes.__file__,
        ce_rankfast.__file__,
        ce_quickfield.__file__,
        ce_outer_clock.__file__,
    ):
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(s, inner=BASIS, aux=ce_outer.AUX, exterior=list(ce_ionpanel.PRIMARY))


def run(i, db, folder):
    s = source()
    measurement = ce_structure.sha(db)
    if (
        not 0 <= i < len(ORDER)
        or len(s["affinity"]) != 6
        or set(s["threads"].values()) != {"1"}
    ):
        raise ValueError("pin six logical CPUs and one thread per kernel")
    method = ORDER[i]
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        fast = method == "pipeline"
        worker = pool.submit(ce_rankfast.solve, 132, 3)
        shape, _ = ce_outer.structure("common")
        m = ce_environment.molecule(shape[4][:8], oxygen_basis=BASIS)
        audit = {}

        def outer():
            op, enuc, info = (ce_lanes if fast else ce_interion).field(
                m, shape, *ce_ionpanel.PRIMARY, 5 if fast else 3
            )
            audit.update(info)
            return op[:3].sum(axis=0), enuc

        solver = ce_lanes if fast else ce_quickfield
        with ThreadPoolExecutor(max_workers=1) as pending:
            field = pending.submit(outer)
            gas, h, g, ground = solver.solve(
                BASIS, ce_outer.AUX, shape=shape, extra=field, workers=3
            )
            extra, _ = field.result()
        through_host = perf_counter() - start
        orbs, bsp, diag, ion = worker.result()
    joined = perf_counter() - start
    load.append(os.getloadavg()[0])
    row, _ = ce_shells.optical(gas, h, g, (orbs, bsp, diag))
    row["bands"].update(
        ce_precision.score(row["bands"]["bands_cm1"], *ce_outer.studies(db, ion))
    )
    elapsed = perf_counter() - start
    used = sum(os.times()[:4]) - sum(cpu[:4])
    load.append(os.getloadavg()[0])
    if s != source() or measurement != ce_structure.sha(db):
        raise RuntimeError("changed sources")
    f = folder / f"arm{i}.npz"
    with f.open("xb") as stream:
        np.savez(
            stream,
            host=h.make_rdm1(),
            ghost=g.make_rdm1(),
            gas=gas.make_rdm1(),
            core=h.get_hcore(),
            field=extra,
            increment=row["matrix_Ha"],
        )
    result = dict(
        method=method,
        database_sha256=measurement,
        source=s,
        ground=ground,
        bands=row["bands"],
        ion=ion,
        wall_s=elapsed,
        cpu_s=used,
        through_host_s=through_host,
        through_join_s=joined,
        outer_s=audit["wall_s"],
        exterior=audit,
        load=load,
        sha=ce_structure.sha(f),
        peak_KiB=[
            resource.getrusage(r).ru_maxrss
            for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
    )
    ce_structure.dump(folder / f"arm{i}.json", result)
    print(i, method, elapsed, used, ground["transform_s"], load, flush=True)


def combine(folder):
    rows = []
    s = json.loads(json.dumps(source()))
    ref = None
    for i, method in enumerate(ORDER):
        row = json.loads((folder / f"arm{i}.json").read_bytes())
        f = folder / f"arm{i}.npz"
        if (
            row.pop("source") != s
            or row["sha"] != ce_structure.sha(f)
            or row["method"] != method
            or (rows and row["database_sha256"] != rows[0]["database_sha256"])
        ):
            raise ValueError("unmatched crossover inputs")
        with np.load(f) as data:
            if ref is None:
                ref = dict(data)
            row["error"] = ce_outer_clock.check(
                rows[0] if rows else row, row, ref, data
            )
        rows.append(row)
    return dict(source=s, runs=rows, **ce_twin.ratios(rows))


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[2], combine(folder))
    else:
        run(int(sys.argv[1]), sys.argv[2], folder)
