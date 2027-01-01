"""Separate configuration mixing from loss of orbital freedom on enlarging k."""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_bright,
    ce_compensation,
    ce_ct,
    ce_defect,
    ce_mg,
    ce_nested,
    ce_structure,
    ce_tdhf,
)

BASE = Path(__file__).with_name("ce_mg_results.json")


def identity():
    source = ce_mg.identity()
    for p in (__file__, ce_nested.__file__, BASE):
        path = Path(p).resolve()
        source["sha256"][str(path.relative_to(BASE.parents[2]))] = ce_structure.sha(
            path
        )
    return source


def partition(varied, fixed):
    """Along k=2 -> k=3, first remove rotations, then allow the third CSF."""
    e1, e2, e3 = (varied[k]["relaxed_eV"] for k in ("one", "joint", "three"))
    f1, f2, f3 = (x["relaxed_eV"] for x in fixed)
    if abs(f3 - e3) > 1e-8 or min(f1 - e1, f2 - e2, f1 - f2, f2 - f3) < -1e-8:
        raise ArithmeticError("variational or common endpoint discrepancy")
    return dict(
        block_at_1_eV=f1 - e1,
        block_at_2_eV=f2 - e2,
        second_configuration_eV=f2 - f1,
        third_configuration_eV=f3 - f2,
        net_3_minus_2_eV=e3 - e2,
    )


def solve(key):
    start = perf_counter()
    ref = json.loads(BASE.read_bytes())["results"][key]["response"]
    if key in ce_defect.COORDINATIONS:
        mf, active, bath, _ = ce_defect.solve(key)
    else:
        mf, active, bath, _ = ce_compensation.solve(**ce_ct.CASES[key])
    occ, vir, gaps, ph, _, _ = ce_tdhf._pairs(mf, active, bath)
    position = mf.mol.intor_symmetric("int1e_r", comp=3)
    dipole = (occ.T @ position @ vir).reshape(3, gaps.size)
    projectors = ce_bright._projectors(mf, active, occ, vir)
    resp, density = ce_bright._interacting(
        mf, occ, vir, gaps, ph, ce_ct.NROOTS, dipole, projectors, exchange=True
    )
    x, y = resp["first_bright_ct"], ref["tdhf"]["first_bright_ct"]
    if (
        x["multiplicity"] != 1
        or x["first_root"] != y["first_root"]
        or abs(x["energy_eV"] - y["energy_eV"]) > 1e-8
        or np.max(np.abs(np.subtract(x["f_tensor"], y["f_tensor"]))) > 1e-10
    ):
        raise ArithmeticError("matched TDHF transition required")
    rows = [
        ce_nested.evaluate(mf, occ, vir, density, bath=bath, pairs=k) for k in (1, 2, 3)
    ]
    return dict(
        line=x,
        nested=rows,
        partition=partition(ref["state_specific"], rows),
        wall_s=perf_counter() - start,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run():
    source = identity()
    if len(source["affinity"]) != 4 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("use four cores and single threaded libraries")
    start, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = dict(zip(ce_mg.CASES, pool.map(solve, ce_mg.CASES), strict=True))
    load.append(os.getloadavg()[0])
    if source != identity():
        raise ArithmeticError("changed input")
    return dict(
        source=source,
        results=rows,
        wall_s=perf_counter() - start,
        load=load,
        load_ok=max(load) < 16,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[1], run())
