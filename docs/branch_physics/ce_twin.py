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
    ce_field_fast,
    ce_interion,
    ce_ionpanel,
    ce_multipole,
    ce_outer,
    ce_outer_clock,
    ce_precision,
    ce_quickfield,
    ce_rankfast,
    ce_shells,
    ce_structure,
)

ORDER = ("reference", "pipeline", "pipeline", "reference")
BASIS = ce_outer_clock.BASIS


def source():
    s = ce_ionpanel.identity()
    for f in (
        __file__,
        ce_rankfast.__file__,
        ce_quickfield.__file__,
        ce_outer_clock.__file__,
    ):
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(s, inner=BASIS, aux=ce_outer.AUX, exterior=list(ce_ionpanel.PRIMARY))


def run(i, db, folder):
    s = source()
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
        worker = pool.submit(ce_rankfast.solve if fast else ce_multipole.solve, 132, 3)
        shape, _ = ce_outer.structure("common")
        m = ce_environment.molecule(shape[4][:8], oxygen_basis=BASIS)
        audit = {}

        def outer():
            op, enuc, info = ce_interion.field(m, shape, *ce_ionpanel.PRIMARY, 3)
            audit.update(info)
            return op[:3].sum(axis=0), enuc

        if fast:
            with ThreadPoolExecutor(max_workers=1) as pending:
                field = pending.submit(outer)
                gas, h, g, ground = ce_quickfield.solve(
                    BASIS, ce_outer.AUX, shape=shape, extra=field, workers=3
                )
                extra, _ = field.result()
        else:
            extra, enuc = outer()
            gas, h, g, ground = ce_field_fast.solve(
                BASIS,
                ce_outer.AUX,
                shape=shape,
                extra=extra,
                extra_nuclear=enuc,
                workers=3,
            )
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
    if s != source():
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


def ratios(rows):
    if tuple(r["method"] for r in rows) != ORDER:
        raise ValueError("unpaired timing")

    def times(r):
        gr = r["ground"]
        ion = r["ion"]
        return [
            r["wall_s"],
            r["cpu_s"],
            ion["timing"]["wall_s"],
            ion["timing"]["gw_s"],
            ion["rank_wall_s"],
            gr["host"]["scf_s"] + gr["ghost"]["scf_s"],
            r["outer_s"],
            r["through_host_s"],
        ]

    t = np.array(list(map(times, rows)))
    if t.shape != (4, 8) or not (np.isfinite(t).all() and t.min() > 0):
        raise ValueError("invalid timing")
    keys = [
        "end_to_end",
        "cpu",
        "gas",
        "gw",
        "multipoles",
        "scf",
        "outer",
        "through_host",
    ]
    a, b = t[[0, 3]], t[[1, 2]]
    loads = [x for r in rows for x in r["load"] + r["ion"]["timing"]["load"]]
    ok = len(loads) == 20 and all(0 <= x < 16 for x in loads)
    return dict(
        load_ok=ok,
        load_range=[min(loads), max(loads)],
        pairs=[dict(zip(keys, r.tolist(), strict=True)) for r in a / b],
        ratio=dict(zip(keys, (a.sum(0) / b.sum(0)).tolist(), strict=True)),
        tenfold=bool(ok and np.min(a[:, 0] / b[:, 0]) >= 10),
    )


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
        ):
            raise ValueError("unmatched crossover inputs")
        with np.load(f) as data:
            if ref is None:
                ref = dict(data)
            row["error"] = ce_outer_clock.check(
                rows[0] if rows else row, row, ref, data
            )
        rows.append(row)
    return dict(source=s, runs=rows, **ratios(rows))


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[2], combine(folder))
    else:
        run(int(sys.argv[1]), sys.argv[2], folder)
