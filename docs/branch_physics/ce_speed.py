"""Three-way timings of the same six attachments with fresh ground states.

One Ce V/GW worker and one embedded RHF parent per run. Linux only, from
a single-threaded process, no GPU. No reuse of converged fields between
measurements. The worker never accesses the parent's electronic state.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_batch,
    ce_ground,
    ce_gwfast,
    ce_ion,
    ce_joint,
    ce_project,
    ce_relax,
    ce_structure,
    ce_timing,
    ce_vertex,
    transfer,
)

# Latin square: each treatment once per position. The serial vs fused
# order alternates. All paths use the same multiprocessing policy.
ORDER = (
    ("fused", "serial", "batch"),
    ("serial", "batch", "fused"),
    ("batch", "fused", "serial"),
)


def identity():
    data = ce_timing.source()
    for path in (
        __file__,
        ce_ground.__file__,
        ce_gwfast.__file__,
        ce_structure.__file__,
        Path(ce_timing.__file__).with_suffix(".json"),
    ):
        file = Path(path).resolve()
        data["sha256"][str(file.relative_to(Path(__file__).resolve().parents[2]))] = (
            ce_structure.sha(file)
        )
    return data


def calculate(method, db, ns=50):
    algorithm = {"serial": ce_relax, "batch": ce_batch, "fused": ce_ground}[method]
    quick = method == "fused"
    if len(list(Path("/proc/self/task").iterdir())) != 1:
        raise RuntimeError("start the Linux CPU benchmark from a single-thread process")
    t, cpu = perf_counter(), os.times()
    load = os.getloadavg()[0]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        if quick:
            output = pool.submit(ce_gwfast.solve, ns)
        else:
            output = pool.submit(ce_ion.solve, ns, ce_joint.LMAX, ce_joint.CUTOFF_HA)
        gas, host, bath, gs = ce_ground.solve(reference=not quick)
        prepared = perf_counter() - t
        cg, active, field, projection, dress = ce_ground.project(gas, host)
        orbs, bsp, diag, ion = output.result()
    joined = perf_counter() - t
    h = np.diag(diag) + ce_project.lift(field, orbs, bsp)
    bands = ce_vertex._bands(host, active, orbs, bsp, h)
    diff, report = algorithm.shifts(gas, host, cg, active, orbs, bsp, h, bath=bath)
    energies = np.array(bands["bands_cm1"][:2]) + (diff[1:] - diff[0]) * HARTREE_CM1
    obs = ce_vertex.score(ion, db)
    scores = transfer._score_pair(energies, obs)
    wall = perf_counter() - t
    used = sum(os.times()[:4]) - sum(cpu[:4])
    # Collect diagnostic copies only after the final score.
    snapshots = dict(
        dm=host.make_rdm1(), gas_dm=gas.make_rdm1(), hcore=host.get_hcore(), field=field
    )
    return dict(
        method=method,
        ion=ion,
        ground=gs,
        projection=projection,
        hybridization=dress,
        mean_field=bands,
        relaxation=report,
        differential_Ha=diff.tolist(),
        relaxed_cm1=energies.tolist(),
        scores=scores,
        host_s=prepared,
        through_projection_s=joined,
        wall_s=wall,
        cpu_s=used,
        load=[load, os.getloadavg()[0]],
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ), snapshots


def check_ion(a, b):
    for k in (
        "ns",
        "lmax",
        "cutoff_Ha",
        "reference",
        "core_Ha",
        "core_residual",
        "core_iterations",
        "virtual_count",
        "ph_dimensions",
        "pole_slots",
    ):
        if a[k] != b[k]:
            raise ArithmeticError(f"core or GW space mismatch: {k}")
    differences = {}
    for x, y in zip(a["states"], b["states"], strict=True):
        if x["key"] != y["key"] or x["poles"] != y["poles"]:
            raise ArithmeticError("GW target mismatch")
        for k in (
            "reference_Ha",
            "energy_Ha",
            "on_shell_Ha",
            "shift_Ha",
            "residue",
            "residual_Ha",
        ):
            d = abs(x[k] - y[k])
            if not d < 1e-10:
                raise ArithmeticError("GW root or residue mismatch")
            differences[k] = max(differences.get(k, 0.0), d)
    return differences


def compare(row, ref, arrays, base):
    errors = {"gw": check_ion(row["ion"], ref["ion"])}

    def check(k, x, y, tol):
        a, b = np.asarray(x), np.asarray(y)
        if a.shape != b.shape:
            raise ArithmeticError(f"different shapes: {k}")
        d = float(np.max(abs(a - b)))
        if not d < tol:
            raise ArithmeticError(f"{k} difference {d:.6g} >= {tol}")
        errors[k] = max(d, errors.get(k, 0.0))

    for key in ("dm", "gas_dm", "hcore", "field"):
        check(key, arrays[key], base[key], 1e-10)
    for name in ("gas", "cluster"):
        g, h = row["ground"][name], ref["ground"][name]
        if any(
            g[k] != h[k] for k in ("basis_sha256", "electrons", "nao", "naux", "cycles")
        ):
            raise ArithmeticError("HF space or iterations changed")
        check("reference_Ha", g["energy_Ha"], h["energy_Ha"], 1e-10)
        if not max(g["gradient_Ha"], h["gradient_Ha"]) < 1e-9:
            raise ArithmeticError("HF gradient")
        for x, y in zip(row["relaxation"][name], ref["relaxation"][name], strict=True):
            if x["cycles"] != y["cycles"] or not (
                max(x["gradient_Ha"], y["gradient_Ha"]) < 1e-7
                and max(x["exclusion"], y["exclusion"]) < 1e-9
            ):
                raise ArithmeticError(
                    "attachment residual, exclusion or cycles changed"
                )
            for k in (
                "frozen_Ha",
                "frozen_bath_Ha",
                "relaxation_Ha",
                "relaxed_bath_Ha",
                "gap_Ha",
            ):
                check("states_Ha", x[k], y[k], 1e-10)
            check("core_change", x["core_change"], y["core_change"], 1e-8)
    for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        check(k, row["mean_field"][k], ref["mean_field"][k], tol)
    check("relaxed_cm1", row["relaxed_cm1"], ref["relaxed_cm1"], 1e-6)
    return errors


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin two cores with single-threaded kernels")
    previous = json.loads(Path(ce_timing.__file__).with_suffix(".json").read_bytes())[
        "runs"
    ][0]
    rows = []
    for group in ORDER:
        for method in group:
            row, arrays = calculate(method, db)
            if not rows:
                base = arrays
                if row["ion"]["reference"] != previous["reference"]:
                    raise ArithmeticError("historical reference changed")
            row["error"] = compare(row, rows[0] if rows else row, arrays, base)
            rows.append(row)
            print(
                method,
                row["wall_s"],
                row["host_s"],
                row["ion"]["timing"]["wall_s"],
                row["relaxation"]["wall_s"],
                flush=True,
            )
    diff = np.subtract(rows[0]["relaxed_cm1"], previous["relaxed_cm1"])
    if identity() != source:
        raise RuntimeError("source changed during run")
    return dict(
        source=source,
        runs=rows,
        load_ok=max(max(r["load"]) for r in rows) < 16,
        previous_start_difference_cm1=diff.tolist(),
        pool="fork",
        ns=50,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
