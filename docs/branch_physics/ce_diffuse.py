"""Oxygen diffuse controls on a common Ce IV solution, independent SCFs."""

from __future__ import annotations

import json
import os
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_batch,
    ce_compensation,
    ce_highfield,
    ce_multipole,
    ce_precision,
    ce_speed,
    ce_structure,
    ce_vertex,
)
from docs.branch_physics import (
    ce_shells as shells,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASIS = ("cc-pvtz", "aug-cc-pvtz", "aug-cc-pvqz")


def identity():
    source = shells.identity(2)
    source.update(oxygen_basis=list(BASIS))
    for name in (
        __file__,
        shells.__file__,
        ce_compensation.__file__,
        ce_batch.__file__,
    ):
        p = Path(name).resolve()
        source["sha256"][str(p.relative_to(shells.BASE.parents[2]))] = ce_structure.sha(
            p
        )
    return source


def run(db, folder):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise ValueError("two CPUs with single-threaded BLAS required")
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    orbs, bsp, diag, ion = ce_multipole.solve(126, 2)
    check = ce_speed.check_ion(ion, json.loads(shells.BASE.read_bytes())["ion"])
    obs = ce_vertex.score(ion, db)
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    rows = []
    for i, name in enumerate(BASIS, len(shells.SETTINGS)):
        t = perf_counter()
        gas, host, ghost, ground = ce_highfield.solve(name, shells.LARGE)
        result, frames = shells.optical(gas, host, ghost, (orbs, bsp, diag))
        bands = result["bands"]
        bands.update(ce_precision.score(bands["bands_cm1"], obs, studies))
        row = dict(
            result,
            case=i,
            basis=name,
            ground=ground,
            scalar_and_optical_s=perf_counter() - t,
        )
        print(i, name, bands["bands_cm1"][:2], flush=True)
        path = folder / f"shell{i}.npz"
        with path.open("xb") as f:
            np.savez(f, **frames)
        row["frame_sha256"] = ce_structure.sha(path)
        rows.append(row)
        load.append(os.getloadavg()[0])
        del gas, host, ghost
    wall = perf_counter() - start
    if source != identity():
        raise RuntimeError("source changed")
    return dict(
        source=source,
        results=rows,
        ion=ion,
        check_ion=check,
        studies=studies,
        load=load,
        wall_s=wall,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[3], run(sys.argv[1], Path(sys.argv[2])))
