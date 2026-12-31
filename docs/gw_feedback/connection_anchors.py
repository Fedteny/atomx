"""Export the reference and moving eight-band Bloch frames for a Si QP mesh diagnostic."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from docs.gw_feedback import connection as c


def sources():
    path = Path(__file__).resolve()
    return c.sources() | {str(path.relative_to(path.parents[2])): c.optics.digest(path)}


def run(root, folder, n):
    t = time.perf_counter()
    cpu = time.process_time()
    load = os.getloadavg()[0]
    src = sources()
    old = json.loads(c.BASE.read_bytes())
    row = old["cases"][f"n{n}"]
    _, nb, gmax, nodes, kb = c.cycle.JOBS[f"n{n}"]
    if not kb or tuple(row["parameters"]) != c.cycle.JOBS[f"n{n}"]:
        raise ValueError("wrong baseline")
    b, blocks, v, d, source = c.cycle_input.load(root / f"s{n}", n, nb)
    if source["inputs_sha256"] != row["source"]["inputs_sha256"]:
        raise ValueError("SCF identity differs")
    m = c.gw.project(blocks, (n,) * 3, b, v, d, nocc=4, gmax=gmax)
    links = c.oc.build(m, (n,) * 3, b)
    out = c.pf.solve(m, links=links, tol=1e-10, nodes=nodes)
    e, u = np.linalg.eigh(out.h)
    arrays = dict(
        e=e,
        u=u,
        ks=m.energies,
        ks_d=m.dipole,
        qp_d=links.dipole(m, u),
        partner=links.partner,
        weights=links.weights,
        overlap=links.overlap,
        b=b,
        volume=m.volume,
    )
    if src != sources():
        raise RuntimeError("source drift")
    dest = folder / f"anchors{n}.npz"
    np.savez_compressed(dest, **arrays)
    report = dict(
        n=n,
        sources=src,
        source=source,
        parameters=row["parameters"],
        residuals=out.residuals,
        sha256=c.optics.digest(dest),
        wall=time.perf_counter() - t,
        cpu=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )
    dest.with_suffix(".json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("mesh", type=int, choices=(4, 6))
    args = p.parse_args()
    run(args.root, args.output, args.mesh)
