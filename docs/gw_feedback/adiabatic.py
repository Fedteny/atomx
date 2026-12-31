"""Static induced correction, cross-check the pole sum and reach a denser mesh."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.methods import periodic_adiabatic as solver
from docs.gw_feedback import bench, feedback
from docs.gw_p0 import cycle, cycle_input
from docs.non_xas import optics


def sources():
    return feedback.sources() | {
        str(p.relative_to(bench.HERE.parents[1])): optics.digest(p)
        for p in [
            Path(__file__),
            Path(solver.__file__),
            bench.HERE / "connection.json",
            bench.HERE / "connection_anchors6.npz",
            bench.HERE / "connection_anchors4.npz",
        ]
    }


def run(root, n):
    start = time.perf_counter()
    cpu = time.process_time()
    load = os.getloadavg()[0]
    b, bl, v, d, source = cycle_input.load(root / f"s{n}", n, 8)
    model = bench.gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=1.55)
    links = bench.conn.build(model, (n,) * 3, b)
    ref = json.loads((bench.HERE / "connection.json").read_bytes())["cases"][f"n{n}"]
    if source["inputs_sha256"] != ref["source"]["inputs_sha256"]:
        raise ValueError("SCF changed")
    with np.load(bench.HERE / f"connection_anchors{n}.npz", allow_pickle=False) as a:
        np.testing.assert_allclose(a["ks"], model.energies, rtol=0, atol=1e-12)
        h = (a["u"] * a["e"][:, None, :]) @ bench.gw._adj(a["u"])
    step = bench.pf.update(model, h, links=links)
    residual = float(np.linalg.norm(step.h - h, axis=(1, 2)).max())
    if residual >= 1e-10:
        raise ArithmeticError("stale LQSGW snapshot")
    t = time.perf_counter()
    ans = solver.solve(model, h, links=links)
    data = {}
    _, x, experiment = feedback.samples()
    for k, resp in [("fixed", ans.parent), ("static", ans.optical)]:
        a = cycle.measure(resp, model.volume)
        a["window_ratio"] = trapezoid(x * np.array(a["imag"]), x) / trapezoid(
            x * experiment.imag, x
        )
        data[k] = a
    for k in ["real", "imag"]:
        np.testing.assert_allclose(
            ref["spectra"]["full"][k], data["fixed"][k], atol=1e-7, rtol=0
        )
    return dict(
        n=n,
        source=source,
        qp_residual=residual,
        spectra=data,
        orders=[24, 40],
        eigenvalues=[np.linalg.eigvalsh(x).tolist() for x in ans.kernels],
        quadrature_change=np.max(abs(ans.kernels[-1] - ans.kernels[-2])),
        response=time.perf_counter() - t,
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        load=[load, os.getloadavg()[0]],
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        affinity=sorted(os.sched_getaffinity(0)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    src = sources()
    rows = {}
    for n in [4, 6]:
        r = run(a.root, n)
        rows[str(n)] = r
        print(
            n,
            r["eigenvalues"],
            r["wall"],
            r["spectra"]["static"]["score"],
            r["spectra"]["static"]["peak_eV"],
            flush=True,
        )
        if src != sources():
            raise RuntimeError("source drift")
        a.out.write_text(
            json.dumps(dict(sources=src, cases=rows), allow_nan=False) + "\n"
        )
