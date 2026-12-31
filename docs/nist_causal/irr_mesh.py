"""Frozen mesh tests of screened and ordinary point-Coulomb self-energy."""

import hashlib
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atomx.properties.transitions import irreducible as se
from docs.nist_poles import vertex

HERE = Path(__file__).resolve()
OUT = HERE.with_suffix(".json")
# radial points, frequency order, |kappa| cutoff, infinite-tail split,
# momentum quadrature. Independent radial and frequency checks for U.
# Repeat a frequency test for both lowest charges after a failed
# coarse-to-fine Z=32 increment. Keep the original mesh and score.
COARSE = (1000, 7, 12, 8, 48)
FINE = (1400, 9, 16, 16, 80)
FREQUENCY = (1400, 10, 16, 8, 80)
RADIAL = (1800, 9, 16, 16, 80)
GRIDS = tuple(
    (z, grid)
    for z in reversed(vertex.CHARGES)
    for grid in ((FINE, COARSE, FREQUENCY, RADIAL) if z == 92 else (FINE, COARSE))
) + ((40, FREQUENCY), (32, FREQUENCY))


def sources():
    return vertex.sources() | {
        str(p.relative_to(HERE.parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (HERE, Path(se.__file__).resolve())
    }


def solve(job):
    start = time.perf_counter()
    z, (points, order, cutoff, split, momentum) = job
    data = se.irreducible_1s2(
        z, points=points, order=order, cutoff=cutoff, split=split, momentum=momentum
    )
    return data | dict(
        seconds=time.perf_counter() - start,
        process_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def reduce(row):
    mesh = row["grid"]
    base = np.array(row["zero"]) + row["one"]
    partials = np.array(row["partials"])
    restore = np.array(row["restored"])
    if (
        partials.shape != (3, mesh[2], 2)
        or restore.shape != (2, 2)
        or base.shape != (2,)
    ):
        raise ValueError("incomplete multipoles")
    raw = base + partials[0].sum(axis=0)
    if not np.array_equal(raw, row["ordinary"]):
        raise ValueError("incorrect unsubtracted series")
    full = raw + (restore - partials[1:].sum(axis=1)).sum(axis=0)
    if not np.array_equal(full, [row["diagonal_F"], row["irreducible_eV"]]):
        raise ValueError("incorrect restored series")
    if not (
        np.isfinite(full).all()
        and np.max(abs(np.asarray(row["overlap"]) - [1.0, 0.0])) < 1e-7
        and np.max(np.abs(row["coulomb_defect"])) < 1e-5
        and np.max(abs(np.subtract(row["residue"], row["pole_limit"]))) < 1e-7
        and row["seconds"] > 0
        and 0 < row["process_peak_KiB"] < 2 * 1024**2
    ):
        raise ValueError("failed radial or resource check")
    return partials[0] - partials[1:].sum(axis=0)


def summarize(rows):
    data = {}
    for (z, grid), r in zip(GRIDS, rows, strict=True):
        if (r["z"], tuple(r["grid"])) != (z, grid):
            raise ValueError("wrong charge or grid")
        data[z, grid] = r, reduce(r)
    summary = {}
    for z in vertex.CHARGES:
        fine, p = data[z, FINE]
        coarse = data[z, COARSE][0]
        band = p[COARSE[2] :].sum(axis=0)
        shift = fine["irreducible_eV"] - coarse["irreducible_eV"]
        summary[str(z)] = dict(
            irr_eV=fine["irreducible_eV"],
            double_mesh_eV=shift,
            angular_eV=band[1],
            other_eV=shift - band[1],
            ordinary_angular_eV=sum(x[1] for x in fine["partials"][0][COARSE[2] :]),
            after_quadratic_angular_eV=sum(
                x[1] - y[1]
                for x, y in zip(
                    fine["partials"][0][COARSE[2] :],
                    fine["partials"][1][COARSE[2] :],
                    strict=True,
                )
            ),
            diagonal_F=fine["diagonal_F"],
            angular_F=band[0],
        )
    for z in (32, 40, 92):
        row = summary[str(z)]
        row["frequency_eV"] = data[z, FREQUENCY][0]["irreducible_eV"] - row["irr_eV"]
    summary["92"]["radial_eV"] = (
        data[92, RADIAL][0]["irreducible_eV"] - summary["92"]["irr_eV"]
    )
    return summary


def main():
    start = time.perf_counter()
    before = sources()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job, row in zip(GRIDS, pool.map(solve, GRIDS), strict=True):
            print(
                job,
                row["seconds"],
                row["diagonal_F"],
                row["irreducible_eV"],
                flush=True,
            )
            rows.append(row)
    out = dict(
        sources=before,
        rows=rows,
        summary=summarize(rows),
        affinity=sorted(os.sched_getaffinity(0)),
        compute_and_score_s=time.perf_counter() - start,
        workers_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
    )
    if sources() != before:
        raise ValueError("source drift")
    OUT.write_text(json.dumps(out, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
