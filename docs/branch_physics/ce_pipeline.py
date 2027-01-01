"""Overlap the native atom and independent scalar host, then couple once.

Single BLAS thread per worker. Keep the atomic allocations out of the host
density-fitting process. Each timed parallel call includes pool lifetime.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from docs.branch_physics import ce_bath, ce_host, ce_ion, transfer


def isolated(db, *, refine_ion=False, overlap=True):
    """Run the atom separately to keep density fitting memory stable."""
    params = (100, 20, 3200.0) if refine_ion else (50, 16, 800.0)
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        future = pool.submit(ce_ion.solve, *params)
        if not overlap:
            # Same process budget and transport, deliberately serialize.
            future.result()
        gas, reference, env = ce_host.environment(True, True, "def2-svp")
        cluster, bath, env["bath"] = ce_bath.polarize(
            reference, ce_host.geometry(True), 0.75
        )
        orbs, bsp, diag, ion = future.result()
    row = ce_host._embedding(
        gas, cluster, (orbs, bsp, diag), bath, False, not refine_ion
    )
    obs = transfer.observations(db)
    for key, line in ion["lines"].items():
        if abs(1e7 / line["measured_nm"] - obs["asd-ce-3-" + key]) > 1e-8:
            raise ValueError("changed gas reference")
    for record in row["routes"].values():
        record.update(transfer._score_pair(record["bands_cm1"], obs))
    row.update(
        ion_parameters=params,
        gas_reference=ion["reference"],
        lines=ion["lines"],
        environment=env,
    )
    return row


def _physical(row):
    """Drop hardware counters only. Keep states, residuals and input hashes."""
    if isinstance(row, dict):
        return {
            k: _physical(v) for k, v in row.items() if k not in ("timing", "wall_s")
        }
    return row


def benchmark(db):
    from pyscf import lib

    source = ce_host.provenance()
    path = Path(ce_host.__file__).with_suffix(".json")
    reference = json.loads(path.read_text())
    if source["sha256"] != reference["source"]["sha256"]:
        raise ValueError("rebuild serial controls from these sources first")
    if (
        any(v != "1" for v in source["threads"].values())
        or len(source["affinity"]) != 2
    ):
        raise RuntimeError("pin two cores with one thread per library")
    source["sha256"]["docs/branch_physics/ce_pipeline.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    source["reference_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    runs = []
    controls = {}
    for key, order in (("svp", "SPPSSP"), ("fine_ion", "SP")):
        fine = key == "fine_ion"
        serial = _physical(reference["results"][key])
        for mode in order:
            load = os.getloadavg()[0]
            memory = lib.current_memory()[0]
            start = os.times()
            wall = perf_counter()
            if mode == "P" or fine:
                row = isolated(db, refine_ion=fine, overlap=mode == "P")
            else:
                row = ce_host.evaluate(db, diagnose=True)
            seconds = perf_counter() - wall
            end = os.times()
            current = json.loads(json.dumps(_physical(row), allow_nan=False))
            # The long series may change DF reduction order as memory fills.
            # Do not time against an unmatched historical series. Retain the
            # full isolated serial control for an independent comparison.
            if fine and mode == "S":
                serial = current
                controls[key] = serial
            if current != serial:
                raise ArithmeticError("nonidentical serial/parallel results")
            frozen = _physical(reference["results"][key])
            if (
                current["gas_reference"] != frozen["gas_reference"]
                or current["lines"] != frozen["lines"]
            ):
                raise ArithmeticError("different atomic solution")
            diff = max(
                abs(x - y)
                for name, data in current["routes"].items()
                for x, y in zip(
                    data["bands_cm1"], frozen["routes"][name]["bands_cm1"], strict=True
                )
            )
            result = dict(
                key=key,
                serial_match=True,
                historical_match=current == frozen,
                max_band_delta_from_series_cm1=diff,
                method=mode,
                wall_s=seconds,
                cpu_s=sum(end[:4]) - sum(start[:4]),
                load=[load, os.getloadavg()[0]],
                rss_before_MB=memory,
                rss_after_MB=lib.current_memory()[0],
                parent_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                children_peak_KiB=resource.getrusage(
                    resource.RUSAGE_CHILDREN
                ).ru_maxrss,
            )
            runs.append(result)
            print(result, flush=True)
    return dict(
        source=source,
        timings=runs,
        isolated_controls=controls,
        load_ok=max(max(x["load"]) for x in runs) < 16,
    )


if __name__ == "__main__":
    import sys

    data = benchmark(sys.argv[1])
    with Path(sys.argv[2]).open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
