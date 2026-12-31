"""Fresh two-leg Kα prediction through Direct scoring. Omit convergence replicas only."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from docs.nist_p0 import compare, complete, kl
from docs.nist_spin import qed
from docs.non_xas import xes


def solve(task):
    name, leg = task
    start = time.perf_counter()
    if leg == "neutral":
        n, l = complete.SPACES["unclipped"]
        r = kl.neutral(name, n)
        rows, counts, gram = kl.se.removal_poles(
            r, kl.LABELS.values(), lmax=l, ceiling=np.finfo(float).max
        )
        data = dict(
            spinor_sha256=kl.breit.spinor_hash(r.orbitals_by_subshell()),
            counts={str(k): v for k, v in counts.items()},
            gram=gram,
            terms_Ha={k: asdict(rows[label]) for k, label in kl.LABELS.items()},
        )
        pair = compare.parts(data)["beyond_spherical"]
        kl.se.ConvolCache(r._bsp_data).release_shared_banks()
    else:
        states, mag = qed.calculate((name, 120), joint=True)
        data = json.loads(json.dumps([states, mag["states"]], allow_nan=False))

        def total(h):
            r = states[h]
            d = r["terms_Ha"]
            return (
                d["DF"]
                + d["Breit"]
                + d["VP"]
                + r["se_Ha"]["shabaev"]
                + r["wk_Ha"]
                + sum(mag["states"][h]["delta_Ha"].values())
            )

        pair = compare.old.doublet(
            *[(total("K") - total(h)) * HARTREE_EV for h in ("L2", "L3")]
        )
    print(name, leg, time.perf_counter() - start, flush=True)
    return pair, data


def run(workers):
    sources = kl.sources()
    tasks = [
        (name, leg) for name in reversed(xes.PANEL) for leg in ("neutral", "holes")
    ]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        results = dict(zip(tasks, pool.map(solve, tasks), strict=True))
    values = {
        name: compare.combine(results[name, "holes"][0], results[name, "neutral"][0])
        for name in xes.PANEL
    }
    # Compare independently assembled photons with the two converged ledgers.
    ledgers = compare.run()
    a = compare.read(qed.HERE / "qed.json")["cases"]
    b = compare.read(qed.HERE / "breit.json")["cases"]
    c = compare.read(kl.HERE / "complete.json")["cases"]
    direct = {}
    for name, refs in compare.read(xes.HERE / "nist.json").items():
        if results[name, "neutral"][1] != c[name]["unclipped"]:
            raise ValueError("neutral state drift")
        if results[name, "holes"][1] != [a[name]["120"], b[name]["120"]["states"]]:
            raise ValueError("hole state drift")
        for k, v in values[name].items():
            if not abs(v - ledgers["energies_eV"]["unclipped"][name][k]) < 1e-8:
                raise ValueError("photon drift")
        if name != "Ne":
            direct[name] = compare.old.doublet(
                *(refs["lines"][k]["direct_eV"] for k in xes.LINES)
            )
    if sources != kl.sources():
        raise ValueError("source drift")
    errors, metrics = compare.score(values, direct)
    return dict(
        energies_eV=values,
        direct_error_eV=errors,
        metrics=metrics,
        sources=ledgers["sources"]
        | {
            str(Path(__file__).resolve().relative_to(xes.ROOT)): xes.digest(
                Path(__file__)
            )
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    out = run(args.workers)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
