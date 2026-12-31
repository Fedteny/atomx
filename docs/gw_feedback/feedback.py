"""Actual Si calculation of the induced GW term, with and without acceleration."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.methods import cauchy_moments as cm
from atomx.methods import periodic_induced as ind
from docs.gw_feedback import bench
from docs.gw_p0 import cycle, cycle_input
from docs.non_xas import optics

HERE = Path(__file__).resolve().parent


def sources():
    return bench.sources() | {
        str(p.relative_to(HERE.parents[1])): optics.digest(p)
        for p in [Path(cm.__file__), Path(ind.__file__), Path(__file__)]
    }


def samples():
    with np.load(optics.ARCHIVE) as d:
        nk, w = d["nk"], d["omega"]
    x = optics.coordinates(nk)
    ref = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    right = np.searchsorted(w, x)
    if min(right) < 1 or max(right) >= len(w):
        raise ValueError("experimental samples out of range")
    return w[np.unique(np.r_[0, right, right - 1])], x, ref


def measure(out, volume):
    w, x, ref = samples()
    rows = {}
    corr = out.induced
    for name, y in [
        ("fixed", out.fixed),
        ("static", out.static),
        ("dynamic", out.alpha),
    ]:
        eps = 1 + 4 * np.pi / volume * y
        obs = np.interp(x, w, eps)
        if not np.isfinite(eps).all() or abs(eps[0].imag) > 1e-8:
            raise ValueError("invalid complex spectrum")
        rows[name] = dict(
            real=obs.real.tolist(),
            imag=obs.imag.tolist(),
            peak_eV=x[np.argmax(obs.imag)] * cycle.q_si.EV,
            score=optics.score(obs, ref),
            minimum_loss=eps[1:].imag.min(),
            window_ratio=trapezoid(x * obs.imag, x) / trapezoid(x * ref.imag, x),
        )
    old = cycle.measure(out.optical, volume)
    for key in ("real", "imag"):
        np.testing.assert_allclose(old[key], rows["fixed"][key], atol=1e-8, rtol=0)
    return dict(
        spectra=rows,
        threshold_eV=corr.threshold * cycle.q_si.EV,
        moment=out.moment,
        fixed_moment=out.optical.moment,
        residual=out.residual,
        fixed_residual=out.optical.residual,
        contact=np.linalg.eigvalsh(corr.contact).tolist(),
        static=np.linalg.eigvalsh(corr.kernel[-1]).tolist(),
        poles=corr.poles,
        dynamic_change=float(np.max(abs(corr.kernel - corr.kernel[-1]))),
    )


def calculate(model, links, h, *, fast=True):
    w = samples()[0]
    return ind.response(
        model,
        h,
        links=links,
        z=w + 1j * optics.ETA,
        fold=cm.fold if fast else ind.direct,
        paired=fast,
    )


def run(root, n, fast=True):
    load = os.getloadavg()[0]
    c = time.process_time()
    t = time.perf_counter()
    b, bl, v, d, source = cycle_input.load(root / f"s{n}", n, 8)
    model = ind.gw.project(bl, (n,) * 3, b, v, d, nocc=4, gmax=1.55)
    links = bench.conn.build(model, (n,) * 3, b)
    sol = ind.pf.solve(model, links=links, nodes=32, tol=1e-10)
    t2 = time.perf_counter()
    out = calculate(model, links, sol.h, fast=fast)
    r = measure(out, model.volume)
    wall = time.perf_counter() - t
    return out, dict(
        n=n,
        source=source,
        fast=fast,
        residuals=sol.residuals,
        wall=wall,
        scf_to_qp=t2 - t,
        response=wall - (t2 - t),
        cpu=time.process_time() - c,
        affinity=sorted(os.sched_getaffinity(0)),
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[load, os.getloadavg()[0]],
        **r,
    )


def timing(root, n):
    runs = []
    first = None
    for tag in "BAABBA":
        out, row = run(root, n, tag == "B")
        if first is None:
            first = out
        row["kernel_difference"] = np.max(
            abs(out.induced.kernel - first.induced.kernel)
        )
        row["alpha_difference"] = np.max(abs(out.alpha - first.alpha))
        row["moment_difference"] = abs(out.moment - first.moment)
        if (
            row["kernel_difference"] > 1e-10
            or row["alpha_difference"] > 1e-7
            or row["moment_difference"] > 1e-10
        ):
            raise ArithmeticError("unequal spectral results")
        runs.append(row)
        print(tag, row["wall"], row["cpu"], flush=True)
    return dict(runs=runs[2:], warmups=runs[:2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--timing", action="store_true")
    a = parser.parse_args()
    src = sources()
    if a.timing:
        result = timing(a.root, a.n)
    else:
        _, result = run(a.root, a.n, not a.direct)
        print(
            result["wall"],
            [
                (k, v["peak_eV"], v["score"]["imag"]["MAE"])
                for k, v in result["spectra"].items()
            ],
            flush=True,
        )
    if src != sources():
        raise ValueError("source drift")
    a.output.write_text(
        json.dumps(dict(sources=src, result=result), allow_nan=False) + "\n"
    )
