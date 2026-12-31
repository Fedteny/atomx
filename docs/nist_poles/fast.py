"""Whole-process ABBA on the same 24 states, timed from the shell."""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.methods import projected_poles as pp
from atomx.numerics.bspline import exchange_reuse, integrals
from docs.nist_dynamics import fast as previous
from docs.nist_mixed import timing
from docs.nist_p0 import compare
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
ARCHIVE = previous.HERE / "fast.json"
ORDER = ("A1", "B1", "B2", "A2")
LABELS = previous.prev.LABELS
LEGS = ("neutral", *previous.breit.HOLES)
STAGES = ("basis_s", "particle_s", "hole_s", "poles_s")


def sources():
    return previous.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [
            ARCHIVE,
            Path(__file__).resolve(),
            *(
                Path(m.__file__).resolve()
                for m in (
                    pp,
                    pp.pt,
                    pp.pt.cp,
                    pp.pt.neutral_df,
                    exchange_reuse,
                    integrals,
                    timing,
                )
            ),
        ]
    }


def _poles(result, method):
    start = perf_counter()
    cache = (pp.ProjectionCache if method is pp else pp.convol.ConvolCache)(
        result._bsp_data
    )
    shells, stacks, gram = method.virtual_basis(result, 11, cache)
    t = perf_counter()
    pair = method.particles(LABELS, shells, stacks, cache)
    u = perf_counter()
    values = {}
    for name, h in previous.old.old.kl.LABELS.items():
        v = pp.pt.cp._holes(list(shells).index(h), list(shells.values()), stacks, cache)
        values[name] = asdict(pp.pt.cp.se.Pole(pair[h], *v))
    end = perf_counter()
    return dict(
        counts={str(k): len(x[2]) for k, x in stacks.items()},
        gram=gram,
        terms_Ha=values,
        basis_s=t - start,
        particle_s=u - t,
        hole_s=end - u,
        poles_s=end - start,
    )


def worker(task):
    n, h, variant = task
    if h != "neutral":
        return previous.worker((n, h, "B"))
    start = perf_counter()
    r, d = previous.solve(n, h)
    d.update(_poles(r, pp if variant == "B" else pp.pt))
    pp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    return d | dict(wall_s=perf_counter() - start)


def verify(n):
    r, d = previous.solve(n, "neutral")
    a = _poles(r, pp.pt)
    b = _poles(r, pp)
    delta = previous.old.old.compare_poles(b, a)
    c = pp.ProjectionCache(r._bsp_data)
    shells, stacks, _ = pp.virtual_basis(r, 11, c)
    ref = pp.convol.ConvolCache(r._bsp_data)
    args = r.Z, r._nuclear_potential, list(shells.values()), list(stacks)
    f, g = (pp.pt.neutral_df.fields(*args, cache) for cache in (ref, c))
    field = {}
    for k, (h, s) in f.items():
        if not np.array_equal(s, g[k][1]):
            raise ValueError("metric changed")
        field[str(k)] = float(np.max(np.abs(h - g[k][0])))
    other = pp.pt.particles(LABELS, shells, stacks, ref)
    new = pp.particles(LABELS, shells, stacks, c)
    pp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    return dict(
        spinor=d["spinor_sha256"],
        field_Ha=field,
        drift_Ha=delta,
        same_basis_Ha={l: abs(other[l] - new[l]) for l in LABELS},
        A=a,
        B=b,
    )


def compute(job):
    before = sources()
    load = os.getloadavg()[0]
    start = perf_counter()
    tasks = [(n, h, job[0]) for n in reversed(xes.PANEL) for h in LEGS]
    tasks.sort(
        key=lambda t: -(xes.PANEL[t[0]][0] ** 2) * (3 if t[1] == "neutral" else 1)
    )
    states = {n: {} for n in xes.PANEL}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        if job == "match":
            states = dict(
                zip(
                    reversed(xes.PANEL),
                    pool.map(verify, reversed(xes.PANEL)),
                    strict=True,
                )
            )
        else:
            for (n, h, _), row in zip(tasks, pool.map(worker, tasks), strict=True):
                states[n][h] = row
    report = None if job == "match" else previous.score(states)
    if before != sources():
        raise ValueError("source changed")
    return dict(
        states=states,
        report=report,
        sources=before,
        job=job,
        workers=4,
        affinity=sorted(os.sched_getaffinity(0)),
        load1=[load, os.getloadavg()[0]],
        pipeline_s=perf_counter() - start,
    )


def collect(folder):
    def read(job):
        row = compare.read(folder / f"{job}.json")
        if row.pop("sources") != sources():
            raise ValueError("mismatched tree")
        wall, user, system, rss = (folder / f"{job}.time").read_text().split()
        return row | dict(
            wall_s=float(wall), cpu_s=float(user) + float(system), peak_KiB=int(rss)
        )

    return dict(sources=sources(), match=read("match"), runs=[read(j) for j in ORDER])


def replay(data):
    if data["sources"] != sources() or len(data["runs"]) != 4:
        raise ValueError("archive drift")
    old = compare.read(ARCHIVE)["runs"][1]["states"]
    match = data["match"]["states"]
    if match.keys() != xes.PANEL.keys():
        raise ValueError("missing validation")
    for n, case in match.items():
        if (
            case["spinor"] != old[n]["neutral"]["spinor_sha256"]
            or previous.old.old.compare_poles(case["B"], case["A"]) != case["drift_Ha"]
            or set(case["field_Ha"]) != set(case["A"]["counts"])
            or set(case["same_basis_Ha"]) != set(LABELS)
            or not all(0 <= v < 1e-10 for v in case["field_Ha"].values())
            or not all(0 <= v < 1e-11 for v in case["same_basis_Ha"].values())
        ):
            raise ValueError("field drift")
    for job, row in zip(("match", *ORDER), [data["match"], *data["runs"]], strict=True):
        if (
            row["job"] != job
            or row["workers"] != 4
            or row["affinity"] != [16, 17, 18, 19]
            or len(row["load1"]) != 2
            or not all(0 <= v < np.inf for v in row["load1"])
            or not 0 < row["peak_KiB"] < 3 * 1024**2
            or not 0 < row["pipeline_s"] <= row["wall_s"] + 0.005
            or not 0 < row["cpu_s"] < np.inf
        ):
            raise ValueError("invalid external timing")
        if job == "match":
            continue
        if previous.score(row["states"]) != row["report"]:
            raise ValueError("score drift")
        for n, states in row["states"].items():
            for h, case in states.items():
                a = old[n][h]
                d, ref = (case, a) if h == "neutral" else (case["state"], a["state"])
                if (
                    not 0 < case["wall_s"] <= row["pipeline_s"]
                    or d["spinor_sha256"] != ref["spinor_sha256"]
                    or not 0 <= d["residual"] <= 1e-9
                    or not 0 <= d["applied_orbital_update_norm"] <= 1e-8
                    or not 0 <= d["relative_equation_residual"] <= 1e-10
                    or (h != "neutral" and case["op"] != a["op"])
                ):
                    raise ValueError("changed state")
            d = states["neutral"]
            if (
                not all(0 < d[k] < d["wall_s"] for k in STAGES)
                or not abs(sum(d[k] for k in STAGES[:3]) - d["poles_s"]) < 1e-9
                or previous.old.old.compare_poles(d, match[n][job[0]]) > 1e-11
            ):
                raise ValueError("changed poles or timer")
    runs = data["runs"]
    controlled = all(x < 8 for r in runs for x in r["load1"])
    stages = {
        k: timing.ratio(
            [sum(case["neutral"][k] for case in r["states"].values()) for r in runs]
        )
        for k in (*STAGES, "scf_s")
    }
    stages["vacancy_s"] = timing.ratio(
        [
            sum(case[h]["wall_s"] for case in r["states"].values() for h in LEGS[1:])
            for r in runs
        ]
    )
    ext = timing.ratio([r["wall_s"] for r in runs])
    return dict(
        controlled=controlled,
        external=ext,
        stages=stages,
        tenfold=controlled and min(ext["forward"], ext["reverse"]) >= 10,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=(*ORDER, "match", "save", "check"))
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    if args.job == "check":
        saved = compare.read(args.folder)
        if replay(saved) != saved["summary"]:
            raise ValueError("summary drift")
    elif args.job == "save":
        data = collect(args.folder)
        data["summary"] = replay(data)
        (args.folder / "panel.json").write_text(
            json.dumps(data, allow_nan=False) + "\n"
        )
        print(data["summary"])
    else:
        row = compute(args.job)
        (args.folder / f"{args.job}.json").write_text(
            json.dumps(row, allow_nan=False) + "\n"
        )
