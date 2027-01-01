"""Matched sensitivity of the WFT oxygen directions to basis enlargement."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from docs.branch_physics import ce_angles, ce_host, ce_ion, ce_vertex, transfer


def run(db):
    """A post-diagnostic convergence check, not a new blind validation."""
    source = ce_angles.provenance()
    path = Path(__file__).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        any(t != "1" for t in source["threads"].values())
        or len(source["affinity"]) != 1
    ):
        raise RuntimeError("pin a single core and one thread per library")
    load = os.getloadavg()[0]
    start = perf_counter()
    # Isolate the atomic high-water mark before subsequent density fitting.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        orbs, bsp, diag, ion = pool.submit(ce_ion.solve, 100, 20, 3200.0).result()
    results = {}
    for basis in ("6-31g", "def2-svp", "def2-tzvp"):
        results[basis] = {}
        for case in ("control", "B_dir"):
            row = ce_angles.evaluate(case, (orbs, bsp, diag), basis=basis)
            print(
                basis,
                case,
                row["wall_s"],
                row["mean_field"]["bands_cm1"][:2],
                flush=True,
            )
            results[basis][case] = row
    obs = ce_vertex.score(ion, db)
    baseline = json.loads(Path(ce_host.__file__).with_suffix(".json").read_text())[
        "results"
    ]["fine_ion"]
    control = results["def2-svp"]["control"]["mean_field"]
    ce_vertex._match(dict(ion=ion, routes=dict(mean_field=control)), baseline)
    for pair in results.values():
        for row in pair.values():
            r = row["mean_field"]
            r.update(transfer._score_pair(r["bands_cm1"], obs))
    timing = dict(
        wall_s=perf_counter() - start,
        load=[load, os.getloadavg()[0]],
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if (
        ce_angles.provenance() != source
        or digest != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise RuntimeError("source changed")
    source["sha256"][str(path.relative_to(path.parents[2]))] = digest
    return dict(source=source, ion=ion, results=results, timing=timing)


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
