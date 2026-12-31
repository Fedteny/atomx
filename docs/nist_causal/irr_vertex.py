"""Extend the existing pair of high-resolution vertex meshes to all nine ions."""

import hashlib
import json
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from docs.nist_poles import vertex

HERE = Path(__file__).resolve()
BASE = vertex.HERE.with_suffix(".json")
OUT = HERE.with_suffix(".json")
GRIDS = vertex.HIGH[-2:]


def sources():
    paths = (HERE, BASE)
    return vertex.sources() | {
        str(p.relative_to(HERE.parents[2])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def summarize(rows):
    if set(rows) != set(map(str, vertex.CHARGES)):
        raise ValueError("wrong nuclear charges")
    legacy = json.loads(BASE.read_bytes())
    if legacy["sources"] != vertex.sources() or legacy["high"][-2:] != rows["92"]:
        raise ValueError("reference vertex archive drifted")
    out = {}
    for z, series in rows.items():
        coarse, fine = series
        for row, grid in zip(series, GRIDS, strict=True):
            b, f = row["bound"], row["free"]
            if (
                b["z"],
                f["z"],
                f["order"],
                b["points"],
                b["order"],
                b["lmax"],
                b["upper"],
            ) != (int(z), int(z), *grid):
                raise ValueError("wrong vertex mesh")
            if not (
                row["seconds"] > 0
                and 0 < row["process_peak_KiB"] < 2 * 1024**2
                and abs(sum(b["windows"][-1]["partial_eV"]) - b["many_eV"]) < 1e-10
            ):
                raise ValueError("inconsistent vertex")
        win = fine["bound"]["windows"]
        parts = win[-1]["partial_eV"]
        out[z] = dict(
            vr_eV=vertex.combined(fine),
            mesh_eV=vertex.combined(fine) - vertex.combined(coarse),
            frequency_eV=sum(parts) - sum(win[-2]["partial_eV"]),
            angular_eV=sum(parts[33:]),
        )
    return out


def main():
    start = time.perf_counter()
    before = sources()
    jobs = [(z, h) for h in reversed(GRIDS) for z in vertex.CHARGES if z != 92]
    rows = {str(z): [] for z in vertex.CHARGES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (z, grid), item in zip(jobs, pool.map(vertex.run, jobs), strict=True):
            rows[str(z)].insert(0, item)
            print(z, grid, item["seconds"], flush=True)
    rows["92"] = json.loads(BASE.read_bytes())["high"][-2:]
    data = dict(
        sources=before,
        rows=rows,
        summary=summarize(rows),
        affinity=sorted(os.sched_getaffinity(0)),
        compute_and_score_s=time.perf_counter() - start,
        workers_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
    )
    if before != sources():
        raise ValueError("source drift")
    OUT.write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
