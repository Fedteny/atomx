"""Do oxygen direction effects survive a change in JK representation?

Repeat both B_dir and the matched host-direction control after the factorial
test. Only O directions vary within each geometry contrast. No ion or host
states are imported from the archived predictions.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import ce_angles, ce_ion, ce_joint, ce_vertex, transfer

CASES = ("control", "B_dir")
NS = 100
ROOT = Path(__file__).resolve().parent


def geometry(case):
    """Check registry, cation sites and O radii before every host solve."""
    if case not in CASES:
        raise ValueError("unknown direction control")
    shape = ce_angles.geometry(case)
    base = ce_angles.geometry("control")
    if (
        any(not np.array_equal(a, b) for a, b in zip(shape[:4], base[:4], strict=True))
        or not np.array_equal(shape[4][8:], base[4][8:])
        or shape[5] != base[5]
        or not np.allclose(
            np.linalg.norm(shape[4][:8], axis=1),
            np.linalg.norm(base[4][:8], axis=1),
            atol=1e-12,
            rtol=0,
        )
    ):
        raise ValueError("changed more than oxygen directions")
    return shape


def _host(case, basis, atom):
    start = perf_counter()
    shape = geometry(case)
    gas, ref, initial = ce_joint._initial(shape, basis)
    initial_s = perf_counter() - start
    auxiliaries = ce_joint.AUXILIARIES
    if basis == ce_joint.ORBITALS[0]:
        auxiliaries = (*auxiliaries, ce_joint.FULL)
    results = {}
    for aux in auxiliaries:
        row = ce_joint._predict((gas, ref), aux, shape, {str(NS): atom})
        row["bands"] = row.pop("predictions")[str(NS)]
        results[aux] = row
        print(case, basis, aux, row["bands"]["bands_cm1"][:2], flush=True)
    return dict(
        oxygen_bohr=shape[4][:8].tolist(),
        initial=initial,
        initial_s=initial_s,
        results=results,
        wall_s=perf_counter() - start,
        worker_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _compare(a, b):
    result = {}
    for field, limit in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        x, y = np.asarray(a[field]), np.asarray(b[field])
        if (
            x.shape != (5,)
            or y.shape != (5,)
            or not np.allclose(x, y, rtol=0, atol=limit)
        ):
            raise ArithmeticError(f"changed endpoint {field}")
        result[field] = float(np.max(abs(x - y)))
    return result


def difference(control, rotated):
    for name in ("gas", "cluster", "polarized"):
        x, y = control["references"][name], rotated["references"][name]
        if any(x[k] != y[k] for k in ("electrons", "nao", "naux", "basis_sha256")):
            raise ValueError("unmatched geometry comparison")
    if (
        control["projection"]["gas_4f_Ha"] != rotated["projection"]["gas_4f_Ha"]
        or control["projection"]["gas_5d_Ha"] != rotated["projection"]["gas_5d_Ha"]
    ):
        raise ValueError("changed gas subtraction")
    a, b = control["bands"], rotated["bands"]
    return dict(
        bands_and_spacing_cm1=(
            ce_joint._observables(b) - ce_joint._observables(a)
        ).tolist(),
        strength=(
            np.array(b["oscillator_strength"]) - a["oscillator_strength"]
        ).tolist(),
        absolute_spacing_error_change_cm1={
            s: abs(b[s]["spacing_error_cm1"]) - abs(a[s]["spacing_error_cm1"])
            for s in (transfer.PRIMARY, transfer.SECOND)
        },
    )


def provenance():
    source = ce_joint.provenance()
    for name in ("ce_joint.json", "ce_parent.py"):
        source["sha256"][str((ROOT / name).relative_to(ROOT.parents[1]))] = (
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        )
    source.pop("oxygen_A")
    source["geometry_case"] = list(CASES)
    return source


def run(db):
    source = provenance()
    if len(source["affinity"]) != 2 or any(
        t != "1" for t in source["threads"].values()
    ):
        raise RuntimeError("pin two cores with one thread per library")
    joint = json.loads((ROOT / "ce_joint.json").read_text())
    before = json.loads((ROOT / "ce_refine.json").read_text())
    if joint["source"]["sha256"] != ce_joint.provenance()["sha256"]:
        raise ValueError("rebuild joint comparison from the same sources")
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        orbs, bsp, diag, ion = pool.submit(
            ce_ion.solve, NS, ce_joint.LMAX, ce_joint.CUTOFF_HA
        ).result()
    t1 = perf_counter()
    load.append(os.getloadavg()[0])
    for archived in (joint["ions"][str(NS)], before["ion"]):
        if any(
            ion[k] != archived[k] for k in ("reference", "lines", "lmax", "cutoff_Ha")
        ):
            raise ArithmeticError("nonidentical atomic solution")
    hosts = {}
    # Run the larger orbital spaces first on separate workers. The atomic
    # process has exited, releasing its large polarization workspace.
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        jobs = {
            (basis, case): pool.submit(_host, case, basis, (orbs, bsp, diag))
            for basis in reversed(ce_joint.ORBITALS)
            for case in CASES
        }
        for basis in ce_joint.ORBITALS:
            hosts[basis] = {case: jobs[basis, case].result() for case in CASES}
    obs = ce_vertex.score(ion, db)
    contrasts = {}
    for basis, rows in hosts.items():
        contrasts[basis] = {}
        for case, data in rows.items():
            for aux, record in data["results"].items():
                bands = record["bands"]
                if case == "B_dir":
                    archived = joint["hosts"][basis]["results"][aux]["predictions"][
                        str(NS)
                    ]
                    record["joint_difference"] = _compare(bands, archived)
                if aux == ce_joint.AUXILIARIES[0]:
                    archived = before["results"][basis][case]["mean_field"]
                    record["refine_difference"] = _compare(bands, archived)
                bands.update(transfer._score_pair(bands["bands_cm1"], obs))
        for aux, a in rows["control"]["results"].items():
            contrasts[basis][aux] = difference(a, rows["B_dir"]["results"][aux])
    load.append(os.getloadavg()[0])
    timing = dict(
        wall_s=perf_counter() - start,
        atomic_stage_s=t1 - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        max_child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    if source != provenance():
        raise RuntimeError("source changed during measurement")
    return dict(
        source=source,
        ion=ion,
        hosts=hosts,
        rotated_minus_control=contrasts,
        timing=timing,
    )


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
