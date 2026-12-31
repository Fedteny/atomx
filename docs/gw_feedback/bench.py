"""Time complete Si SCF → connected LQSGW → static BSE → three scores."""

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from atomx.methods import optical_connection as conn
from atomx.methods import periodic_feedback as pf
from atomx.methods import periodic_gw as gw
from docs.gw_p0 import cycle, cycle_input
from docs.non_xas.optics import digest

HERE = Path(__file__).resolve().parent
clock = time.perf_counter


def sources():
    files = [Path(__file__), Path(conn.__file__), Path(pf.__file__)]
    return cycle.sources() | {
        str(p.relative_to(HERE.parents[1])): digest(p) for p in files
    }


def identity(folder):
    out = folder / "OUT.ABACUS"
    # eig_occ includes a timestamp. The actual numbers and every PW coefficient
    # must match across independently executed ground states.
    h = hashlib.sha256()
    for row in (out / "eig_occ.txt").read_bytes().splitlines(keepends=True):
        if not row.startswith(b"# Written at"):
            h.update(row)
    for p in sorted(out.glob("wfk*_pw.dat")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + r.ru_utime + r.ru_stime


def run(folder, abacus, n, fast):
    affinity = list(os.sched_getaffinity(0))
    if len(affinity) != 1:
        raise ValueError("pin one CPU")
    load0 = os.getloadavg()[0]
    c = cpu()
    t = clock()
    with (folder / "run.log").open("wb") as log:
        subprocess.run(
            [abacus], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    ts = clock()
    b, bl, v, d, src = cycle_input.load(folder, n, 8)
    ti = clock()
    model = gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=1.55, fast=fast)
    links = conn.build(model, (n,) * 3, b)
    tp = clock()
    out = pf.solve(
        model,
        links=links,
        nodes=32,
        tol=1e-10,
        batch=fast,
        history_size=6 if fast else 1,
    )
    tg = clock()
    hks = model.energies[:, :, None] * np.eye(8)
    values = {}
    for key, h, bse in [("ks", hks, False), ("qp", out.h, False), ("bse", out.h, True)]:
        resp = pf.optical(model, h, links=links, bse=bse)
        values[key] = cycle.measure(resp, model.volume)
    wall = clock() - t
    used = cpu() - c
    load1 = os.getloadavg()[0]
    mats = {
        k: getattr(out.result, k)
        for k in ("exchange", "correlation", "hartree", "z", "h")
    }
    stats = dict(
        method="B" if fast else "A",
        n=n,
        wall=wall,
        cpu=used,
        load=[load0, load1],
        affinity=affinity,
        scf=ts - t,
        read=ti - ts,
        project=tp - ti,
        iterate=tg - tp,
        optics_and_score=wall - (tg - t),
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scf_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        identity=identity(folder),
        source=src,
        residuals=out.residuals,
        spectra=values,
    )
    return stats, mats | dict(solution=out.h)


def series(src, dest, abacus, n):
    start = sources()
    dest.mkdir(parents=True, exist_ok=False)
    # Warm the compiled fast gather outside the four timed solves.
    b, bl, v, d, _ = cycle_input.load(src, n, 8)
    gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=1.55, fast=True)
    for j, method in enumerate("ABBA"):
        folder = dest / str(j)
        folder.mkdir()
        for f in ("INPUT", "STRU", "KPT", "Si.UPF"):
            shutil.copyfile(src / f, folder / f)
        row, mats = run(folder, abacus, n, method == "B")
        if sources() != start:
            raise RuntimeError("source drift")
        row.update(sources=start, abacus_sha256=digest(abacus))
        (folder / "stats.json").write_text(json.dumps(row, allow_nan=False) + "\n")
        np.savez(folder / "matrices.npz", **mats)
        print(
            j,
            method,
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
    a = p.parse_args()
    series(a.source, a.dest, a.abacus.resolve(), a.n)
