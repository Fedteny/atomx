"""Isolated single-thread Ni d8 map experiment. Run each comparison separately."""

import argparse
import collections
import functools
import json
import os
import resource
import time
from pathlib import Path
from time import perf_counter as now

import numpy as np

from scripts import tier2_rixs as t

cs = t.cs


def batched(check=None):
    st, h, d, nc = t.atomx_model()
    st = np.asarray(st)
    i, n = nc == 6, nc == 5
    e, U = np.linalg.eigh(h[np.ix_(i, i)])
    mid, V = np.linalg.eigh(h[np.ix_(n, n)])
    g = np.flatnonzero(e - e[0] < 1e-8)
    assert len(g) == 3
    D = {
        c: cs._one_body_sparse(
            st[i], st[n], [(a, b, x) for (a, b, q), x in d.items() if q == c]
        )
        @ U
        for c in "zyLR"
    }
    T = {c: V.conj().T @ m for c, m in D.items()}
    maps = np.zeros((201, 171, 4))
    xas = np.zeros(201)
    total = 0.0
    for ig in g:
        den = t.INC[:, None] - (mid - e[ig]) + 1j * t.P["core_hwhm"]
        spec = abs(T["z"][:, ig]) ** 2 / 3
        total += spec.sum()
        xas += t.lorentz(t.INC, mid - e[ig], spec, t.P["core_hwhm"])
        L = t.P["loss_hwhm"]
        broad = L / np.pi / ((t.LOSS[None, :] - (e - e[ig])[:, None]) ** 2 + L**2)
        for j, (a, b) in enumerate(t.CHANNELS):
            A = (T[a][:, ig] / den) @ T[b].conj()
            if check is not None:
                orig = np.stack(
                    [
                        D[b].conj().T @ (V @ ((V.conj().T @ D[a][:, ig]) / x))
                        for x in den
                    ]
                )
                check.append(float(abs(orig - A).max()))
            maps[:, :, j] += (abs(A) ** 2 / 3) @ broad
    assert abs(total - 4 / 15) < 1e-9
    return dict(initial=e, intermediate=mid, xas=xas, rixs=maps)


gaunt = functools.cache(cs._gaunt_tables)
shell = functools.cache(t.ed_dmft._shell_k)


def cached(check=None, model=False):
    old = cs._gaunt_tables, t.ed_dmft._shell_k
    try:
        cs._gaunt_tables = gaunt
        t.ed_dmft._shell_k = shell
        return t.atomx_model() if model else batched(check)
    finally:
        cs._gaunt_tables, t.ed_dmft._shell_k = old


def main(arm, output):
    here = Path(__file__).resolve().parent
    names = collections.Counter()
    secs = collections.Counter()

    def wrap(obj, key):
        f = getattr(obj, key)

        def call(*args, **kw):
            t0 = now()
            v = f(*args, **kw)
            secs[key] += now() - t0
            names[key] += 1
            return v

        setattr(obj, key, call)
        return f

    orig = wrap(np.linalg, "eigh")
    sparse = wrap(cs, "_one_body_sparse")
    start = now()
    try:
        ref = t.atomx()
        wall = now() - start
    finally:
        np.linalg.eigh = orig
        cs._one_body_sparse = sparse
    amps = []
    coldwall = None
    if arm == "C":
        t0 = now()
        cold = cached()
        coldwall = now() - t0
        fast = cached(amps)
        for name in fast:
            np.testing.assert_array_equal(fast[name], cold[name])
        for x, y in zip(t.atomx_model(), cached(model=True), strict=True):
            if isinstance(x, dict):
                assert x == y
            else:
                np.testing.assert_array_equal(x, y)
    else:
        fast = batched(amps)
    cmp = t.compare(ref, fast)
    path = t.CASE.parent / "spectra.npz"
    with np.load(path) as dat:
        ed = t.compare(fast, {k: dat["edrixs_" + k] for k in ref})
    report = dict(
        cold_angular_seconds=coldwall,
        profile=dict(count=names, seconds=secs, wall=wall),
        vsA=cmp,
        vsEDRIXS=ed,
        amplitude_max=max(amps),
        hashes={
            p.name: t.digest(p)
            for p in (
                Path(__file__),
                here / "prereg.md",
                here / "preregC.md",
                t.SOURCE,
                t.CASE,
                path,
                Path(cs.__file__),
                Path(t.ed_dmft.__file__),
            )
        },
        affinity=list(os.sched_getaffinity(0)),
        runs=[],
    )
    print(json.dumps(report), flush=True)
    assert cmp["passed"] and ed["passed"] and max(amps) < 1e-11
    assert max(max(x.values()) for x in cmp["spectra"].values()) < 1e-10
    ratios = []
    for order in ["A" + arm, arm + "A"] * 2:
        measure = {}
        for key in order:
            load = os.getloadavg()[0]
            cpu = time.process_time()
            wall = now()
            out = ({"A": t.atomx, "C": cached, "B": batched}[key])()
            seconds = now() - wall
            cpuratio = (time.process_time() - cpu) / seconds
            after = os.getloadavg()[0]
            measure[key] = seconds
            gate = max(load, after) < 16 and cpuratio >= 0.85
            entry = dict(
                tag=key,
                wall=seconds,
                cpu_ratio=cpuratio,
                load=[load, after],
                pass_guard=gate,
            )
            report["runs"].append(entry)
            print(entry, flush=True)
            for name in out:
                np.testing.assert_array_equal(
                    out[name], (ref if key == "A" else fast)[name]
                )
        ratios.append(measure["A"] / measure[arm])
    report.update(
        pairs=ratios,
        median_ratio=np.median(ratios),
        all_pass=all(row["pass_guard"] for row in report["runs"]),
        maxrss_KiB=resource.getrusage(0).ru_maxrss,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("ratios", ratios, np.median(ratios), report["all_pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["B", "C"])
    parser.add_argument("output", type=Path)
    params = parser.parse_args()
    main(params.arm, params.output)
