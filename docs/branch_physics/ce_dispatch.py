"""Same-kernel ABBA for simultaneous GW and SCF with CPU partitions.

The baseline runs the 804cc0e5 fastest lane configuration unchanged.
Pin only the calling thread before launching each crew, restore it on all
exits, and leave other processes untouched. Linux, one BLAS thread.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_crossover,
    ce_environment,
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
    s["baseline"] = "804cc0e58c75b2eee9ca5e0d091a027a3c4eac13"
    for f in (
        __file__,
        ce_twin.__file__,
        ce_crossover.__file__,
        ce_lanes.__file__,
        ce_rankfast.__file__,
        ce_quickfield.__file__,
        ce_outer_clock.__file__,
    ):
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(s, inner=BASIS, aux=ce_outer.AUX, exterior=list(ce_ionpanel.PRIMARY))


def schedule(cpus, method):
    """Give GW one third of the physical cores (prior CPU share 42/121).

    On 12 cores launch four rank workers and reserve the other eight for
    five exterior plus three host workers. Six-core runs measure contention
    with two ranks and smaller concurrent pools. Keep nominal tasks intact.
    """
    cpus = sorted(cpus)
    n = len(cpus)
    if n not in (6, 12) or len(set(cpus)) != n or method not in ORDER:
        raise ValueError("unregistered dispatch")
    if method == "reference":
        return dict(gas=cpus, crystal=cpus, ranks=3, outer=5, host=3)
    k = n // 3
    return dict(
        gas=cpus[:k],
        crystal=cpus[k:],
        ranks=k,
        outer=5 if n == 12 else 3,
        host=3 if n == 12 else 2,
    )


@contextmanager
def bind(cpus):
    before = os.sched_getaffinity(0)
    if not cpus or not set(cpus).issubset(before):
        raise ValueError("outside task CPU budget")
    try:
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != set(cpus):
            raise RuntimeError("CPU budget changed")
        yield
    finally:
        os.sched_setaffinity(0, before)


def _ion(plan):
    with bind(plan["gas"]):
        return ce_rankfast.solve(132, plan["ranks"])


def run(i, db, folder):
    s = source()
    measurement = ce_structure.sha(db)
    if (
        not 0 <= i < len(ORDER)
        or len(list(Path("/proc/self/task").iterdir())) != 1
        or set(s["threads"].values()) != {"1"}
    ):
        raise ValueError("start with single-threaded kernels and parent")
    method = ORDER[i]
    plan = schedule(s["affinity"], method)
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        worker = pool.submit(_ion, plan)
        with bind(plan["crystal"]):
            shape, _ = ce_outer.structure("common")
            m = ce_environment.molecule(shape[4][:8], oxygen_basis=BASIS)
            audit = {}

            def outer():
                op, enuc, info = ce_lanes.field(
                    m, shape, *ce_ionpanel.PRIMARY, plan["outer"]
                )
                audit.update(info)
                return op[:3].sum(axis=0), enuc

            with ThreadPoolExecutor(max_workers=1) as pending:
                field = pending.submit(outer)
                gas, h, g, ground = ce_lanes.solve(
                    BASIS, ce_outer.AUX, shape=shape, extra=field, workers=plan["host"]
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
        schedule=plan,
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
            or row["schedule"] != schedule(s["affinity"], method)
            or row["ion"]["workers"] != row["schedule"]["ranks"]
            or row["ground"]["workers"] != row["schedule"]["host"]
            or row["exterior"]["workers"] != row["schedule"]["outer"]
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
