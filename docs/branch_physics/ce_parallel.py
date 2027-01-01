"""Matched six-attachment TZVP crossover, including physical gas and host SCF."""

import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import (
    ce_ground,
    ce_gwfast,
    ce_relax,
    ce_speed,
    ce_structure,
    ce_tile,
)
from docs.branch_physics import (
    ce_throughput as clock,
)

ORDER = ("serial", "parallel", "parallel", "serial")
FILES = ("a0", "b0", "b1", "a1", "tile2", "parallel2")


def identity(method):
    src = clock.identity("serial" if method == "serial" else "tile")
    src.update(
        baseline="727b75bc568120ea5482e6e3fab5bdb4510ff8c0",
        workers=len(src["affinity"]) - 1 if method == "parallel" else 1,
    )
    files = [__file__]
    if method == "parallel":
        from docs.branch_physics import ce_multipole

        files.append(ce_multipole.__file__)
    for f in files:
        path = Path(f).resolve()
        src["sha256"][str(path.relative_to(Path(__file__).resolve().parents[2]))] = (
            ce_structure.sha(path)
        )
    return src


def setting(index):
    if index not in range(len(FILES)):
        raise ValueError("unknown panel")
    return (ORDER + ("tile", "parallel"))[index], 6 if index < 4 else 2


def sample(index, db, directory):
    method, ncpu = setting(index)
    src = identity(method)
    cpus = src["affinity"]
    if (
        len(cpus) != ncpu
        or set(src["threads"].values()) != {"1"}
        or len(list(Path("/proc/self/task").iterdir())) != 1
    ):
        raise RuntimeError("require the registered CPU count and single-threaded BLAS")
    if (
        len(
            {
                tuple(
                    (Path(f"/sys/devices/system/cpu/cpu{i}/topology") / x)
                    .read_text()
                    .strip()
                    for x in ("physical_package_id", "core_id")
                )
                for i in cpus
            }
        )
        != ncpu
    ):
        raise RuntimeError("use distinct physical cores")
    solver, args = ce_gwfast.solve, (clock.NS,)
    if method == "parallel":
        from docs.branch_physics import ce_multipole

        solver, args = ce_multipole.solve, (clock.NS, src["workers"])
    ground, relax = (
        (ce_ground.solve, ce_relax.shifts)
        if method == "serial"
        else (ce_tile.solve, ce_ground.shifts)
    )
    row, arrays = clock.measure(method, db, src, identity, ground, relax, solver, args)
    base = directory / FILES[index]
    with base.with_suffix(".npz").open("xb") as f:
        np.savez(f, **arrays)
    ce_structure.dump(base.with_suffix(".json"), row)


def combine(directory):
    rows = []
    for i, name in enumerate(FILES):
        method, ncpu = setting(i)
        row = json.loads((directory / f"{name}.json").read_bytes())
        src = json.loads(json.dumps(identity(method)))
        cpus = row["source"]["affinity"]
        src.update(affinity=cpus, workers=ncpu - 1 if method == "parallel" else 1)
        if (
            row["method"] != method
            or row["source"] != src
            or len(cpus) != ncpu
            or (rows and cpus != rows[0]["source"]["affinity"][:ncpu])
        ):
            raise ArithmeticError("different model, source or processors")
        with np.load(directory / f"{name}.npz") as data:
            if not rows:
                base = dict(data)
            row["error"] = ce_speed.compare(row, rows[0] if rows else row, data, base)
        rows.append(row)
    return dict(
        runs=rows,
        load_ok=max(max(r["load"] + r["ion"]["timing"]["load"]) for r in rows) < 16,
    )


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[3], combine(Path(sys.argv[2])))
    else:
        sample(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
