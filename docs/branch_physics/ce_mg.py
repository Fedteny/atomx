"""Bright neutral charge transfer with a localized compensated pair in YAG.

Compare both coordination arms. The primary experiment is the two-pair
calculation, with one and three as rank controls. Never relabel a failed
branch or select a geometry by its optical energy.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import (
    ce_bright,
    ce_coherent,
    ce_compensation,
    ce_ct,
    ce_defect,
    ce_structure,
)
from scripts.experimental_sources import ce_mg as lab

CASES = ("octahedral", "tetrahedral", "Mg_oct", "Mg_tet")
PAIRS = {"one": (1, False), "fixed": (2, False), "joint": (2, True), "three": (3, True)}


def identity():
    source = ce_ct.provenance()
    root = Path(__file__).resolve().parents[2]
    for p in (
        __file__,
        ce_coherent.__file__,
        ce_structure.__file__,
        ce_defect.__file__,
        ce_defect.FILE,
        Path(ce_ct.__file__).with_suffix(".json"),
    ):
        path = Path(p).resolve()
        source["sha256"][str(path.relative_to(root))] = ce_structure.sha(path)
    return source


def _relax(mf, occ, vir, density, *, bath):
    result = {}
    for name, (n, opt) in PAIRS.items():
        t = perf_counter()
        try:
            r = ce_coherent.evaluate(
                mf, occ, vir, density, bath=bath, pairs=n, optimize_coefficients=opt
            )
        except ArithmeticError as exc:
            r = dict(status="unresolved", reason=str(exc))
        r["wall_s"] = perf_counter() - t
        result[name] = r
    return result


def case(key):
    t = perf_counter()
    cpu = process_time()
    load = os.getloadavg()[0]
    if key in ce_defect.COORDINATIONS:
        mf, active, bath, env = ce_defect.solve(key)
    else:
        mf, active, bath, env = ce_compensation.solve(**ce_ct.CASES[key])
    r = ce_bright.evaluate(
        mf, active, bath, nroots=ce_ct.NROOTS, on_bright=partial(_relax, bath=bath)
    )
    if set(r["state_specific"]) != set(PAIRS):
        raise ArithmeticError("no isolated bright CT mode")
    if key in ce_ct.CASES:
        prev = json.loads(Path(ce_ct.__file__).with_suffix(".json").read_bytes())[
            "CeIV"
        ][key]["response"]
        for model in ("independent", "rpa", "tdhf"):
            x, y = [b[model]["first_bright_ct"] for b in (prev, r)]
            if (
                x["first_root"] != y["first_root"]
                or abs(x["energy_eV"] - y["energy_eV"]) > 1e-8
                or abs(x["oscillator_strength"] - y["oscillator_strength"]) > 1e-10
            ):
                raise ArithmeticError("changed initial CT state")
        if (
            abs(
                prev["state_specific"]["relaxed_eV"]
                - r["state_specific"]["one"]["relaxed_eV"]
            )
            > 1e-8
        ):
            raise ArithmeticError("changed one-pair endpoint")
    return dict(
        environment=env,
        response=r,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
    )


def compare(r, edge):
    result = {"tdhf": r["tdhf"]["first_bright_ct"]["energy_eV"] - edge}
    for name, pair in r["state_specific"].items():
        result[name] = (
            pair["relaxed_eV"] - edge if pair["status"] == "fixed NTO pairs" else None
        )
    return result


def run(db):
    source = identity()
    if len(source["affinity"]) != 4 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("use four cores, one thread per worker")
    t, cpu = perf_counter(), os.times()
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = {name: pool.submit(case, name) for name in CASES}
        rows = {name: job.result() for name, job in tasks.items()}
    obs = lab.read(db)["ct"]
    edge = 1e7 / obs["nm"] * HARTREE_EV / HARTREE_CM1
    for key, row in rows.items():
        row["minus_onset_eV"] = compare(row["response"], edge)
        print(key, row["minus_onset_eV"], row["wall_s"], flush=True)
    if source != identity():
        raise RuntimeError("measurement source changed")
    return dict(
        source=source,
        experiment=obs,
        onset_eV=edge,
        results=rows,
        load_ok=max(max(x["load"]) for x in rows.values()) < 16,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
