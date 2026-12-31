"""Compare two fast solvers at fixed projection, including new SCF runs."""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from docs.gw_feedback import bench, chain


def sources():
    p = Path(__file__).resolve()
    return chain.sources() | {
        str(p.relative_to(bench.HERE.parents[1])): bench.digest(p)
    }


def run(src, dest, exe):
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("pin one CPU")
    start = sources()
    dest.mkdir(parents=True, exist_ok=False)
    b, bl, v, d, _ = bench.cycle_input.load(src, 4, 8)
    bench.gw.project(bl, (4,) * 3, b, v, d, nocc=4, gmax=1.55, fast=True)
    for j, tag in enumerate("ABBA"):
        folder = dest / str(j)
        folder.mkdir()
        for f in ("INPUT", "STRU", "KPT", "Si.UPF"):
            shutil.copyfile(src / f, folder / f)
        if tag == "A":
            row, mats = bench.run(folder, exe, 4, True)
            row.update(method="A", solver="damped_batched")
        else:
            row, mats = chain.execute(folder, exe, 4, True, False)
            row.update(solver="paired_batched")
        if start != sources():
            raise ValueError("source drift")
        row.update(sources=start, abacus_sha256=bench.digest(exe))
        (folder / "stats.json").write_text(json.dumps(row, allow_nan=False) + "\n")
        np.savez(folder / "matrices.npz", **mats)
        print(
            j,
            tag,
            row["wall"],
            row["scf"],
            row["load"],
            row["cpu"] / row["wall"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("abacus", type=Path)
    a = p.parse_args()
    run(a.source, a.dest, a.abacus.resolve())
