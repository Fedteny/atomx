"""Matched cold SCF to optical scores, with independent wavefunctions each run."""

import argparse
import json
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from atomx.methods import periodic_batch as batch
from docs.gw_feedback import bench, feedback
from docs.gw_p0 import cycle, cycle_input
from docs.non_xas.optics import digest


def sources():
    return feedback.sources() | {
        str(p.relative_to(bench.HERE.parents[1])): digest(p)
        for p in (Path(__file__), Path(batch.__file__))
    }


def execute(folder, executable, n, fast, dynamic):
    start_load = os.getloadavg()[0]
    cpu0 = bench.cpu()
    start = time.perf_counter()
    with (folder / "run.log").open("wb") as log:
        subprocess.run(
            [executable], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    scf = time.perf_counter()
    b, bl, v, d, src = cycle_input.load(folder, n, 8)
    init = time.perf_counter()
    model = bench.gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=1.55, fast=fast)
    links = bench.conn.build(model, (n,) * 3, b)
    project = time.perf_counter()
    if fast:
        out = batch.solve(model, links=links, tol=1e-10)
    else:
        out = bench.pf.solve(model, links=links, tol=1e-10, batch=False, history_size=1)
    iterate = time.perf_counter()
    ks = model.energies[:, :, None] * np.eye(8)
    stats = {}
    for key, h in (("ks", ks), ("qp", out.h)):
        resp = bench.pf.optical(model, h, links=links, bse=False)
        stats[key] = cycle.measure(resp, model.volume)
    extra = {}
    if dynamic:
        ans = feedback.calculate(model, links, out.h, fast=fast)
        result = feedback.measure(ans, model.volume)
        stats.update(result.pop("spectra"))
        extra = result
    else:
        resp = bench.pf.optical(model, out.h, links=links)
        stats["bse"] = cycle.measure(resp, model.volume)
    end = time.perf_counter()
    used = bench.cpu() - cpu0
    load = os.getloadavg()[0]
    mats = {
        k: getattr(out.result, k)
        for k in ("exchange", "correlation", "hartree", "z", "h")
    }
    return dict(
        method="B" if fast else "A",
        n=n,
        wall=end - start,
        cpu=used,
        load=[start_load, load],
        affinity=sorted(os.sched_getaffinity(0)),
        scf=scf - start,
        read=init - scf,
        project=project - init,
        iterate=iterate - project,
        optics_and_score=end - iterate,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scf_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        identity=bench.identity(folder),
        source=src,
        residuals=out.residuals,
        spectra=stats,
        extra=extra,
    ), mats | dict(solution=out.h)


def run(src, dest, exe, n, dynamic):
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("use one CPU")
    start = sources()
    dest.mkdir(parents=True, exist_ok=False)
    # Warm the JIT on independent arrays. No projected inputs are reused.
    b, bl, v, d, _ = cycle_input.load(src, n, 8)
    bench.gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=1.55)
    if dynamic:
        feedback.cm.fold(np.ones(2), np.ones((3, 2), complex), np.array([1j]))
    for j, tag in enumerate("ABBA"):
        folder = dest / str(j)
        folder.mkdir()
        for f in ("INPUT", "STRU", "KPT", "Si.UPF"):
            shutil.copyfile(src / f, folder / f)
        row, mats = execute(folder, exe, n, tag == "B", dynamic)
        if start != sources():
            raise ValueError("source drift")
        row.update(sources=start, abacus_sha256=digest(exe))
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
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--dynamic", action="store_true")
    a = p.parse_args()
    run(a.source, a.dest, a.abacus.resolve(), a.n, a.dynamic)
