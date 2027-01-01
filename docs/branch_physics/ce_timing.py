"""Paired rebuilds of three constrained attachments at a matched B geometry."""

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

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_angles,
    ce_batch,
    ce_host,
    ce_ion,
    ce_joint,
    ce_modes,
    ce_project,
    ce_relax,
    ce_vertex,
    transfer,
)

_BASIS = "def2-svp"
_AUX = "def2-universal-jkfit"
_NS = 50


def calculate(db, method):
    """Identical independent ground-state preparation including pool lifetime."""
    implementation = {"batch": ce_batch, "serial": ce_relax}[method]
    start, cpu = perf_counter(), os.times()
    load = os.getloadavg()[0]
    shape = ce_angles.geometry("B_dir")
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        future = pool.submit(ce_ion.solve, _NS, ce_joint.LMAX, ce_joint.CUTOFF_HA)
        g, c, _ = ce_joint._initial(shape, _BASIS)
        gas, ref = (ce_joint._reference(m, _AUX) for m in (g, c))
        del g, c
        cluster, bath, polar = ce_modes.polarize(ref, 0.75, geometry=shape)
        orbs, bsp, diag, ion = future.result()
    ground = perf_counter() - start
    cg, cc, parts, projection = ce_project.project(gas, cluster)
    active, dress = ce_host.dress(cluster, cc)
    fc = cluster.get_fock()
    field = sum(parts.values()) + (active.T @ fc @ active - cc.T @ fc @ cc)
    h = np.diag(diag) + ce_project.lift(field, orbs, bsp)
    bands = ce_vertex._bands(cluster, active, orbs, bsp, h)
    dt, relax = implementation.shifts(gas, cluster, cg, active, orbs, bsp, h, bath=bath)
    energies = np.array(bands["bands_cm1"][:2]) + (dt[1:] - dt[0]) * HARTREE_CM1
    obs = ce_vertex.score(ion, db)
    scores = transfer._score_pair(energies, obs)
    end = os.times()
    return dict(
        method=method,
        reference=ion["reference"],
        lines=ion["lines"],
        atomic_timing=ion["timing"],
        gas=ce_joint._audit(gas, _AUX),
        cluster=ce_joint._audit(cluster, _AUX),
        polarization=polar,
        projection=projection,
        hybridization=dress,
        mean_field=bands,
        differential_Ha=dt.tolist(),
        relaxation=relax,
        relaxed_cm1=energies.tolist(),
        scores=scores,
        ground_s=ground,
        wall_s=perf_counter() - start,
        cpu_with_child_s=sum(end[:4]) - sum(cpu[:4]),
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
    )


def compare(row, reference):
    """Compare individual state energies and density gates before using any timings."""
    for k in (
        "reference",
        "lines",
        "gas",
        "cluster",
        "projection",
        "hybridization",
        "mean_field",
    ):
        if row[k] != reference[k]:
            raise ArithmeticError(f"initial state differs: {k}")
    worst = 0.0
    for region in ("gas", "cluster"):
        for a, b in zip(
            row["relaxation"][region], reference["relaxation"][region], strict=True
        ):
            for k in (
                "frozen_Ha",
                "frozen_bath_Ha",
                "relaxation_Ha",
                "relaxed_bath_Ha",
                "gap_Ha",
            ):
                worst = max(worst, abs(a[k] - b[k]))
            if not (
                max(a["gradient_Ha"], b["gradient_Ha"]) < 1e-7
                and max(a["exclusion"], b["exclusion"]) < 1e-9
                and a["cycles"] == b["cycles"]
                and abs(a["core_change"] - b["core_change"]) < 1e-8
            ):
                raise ArithmeticError("different stationarity or convergence history")
    delta = float(
        np.max(abs(np.asarray(row["relaxed_cm1"]) - reference["relaxed_cm1"]))
    )
    if not (worst < 1e-10 and delta < 1e-6):
        raise ArithmeticError("attachment mismatch")
    return dict(state_Ha=worst, transition_cm1=delta)


def source():
    result = ce_joint.provenance()
    for path in (
        Path(__file__),
        Path(ce_batch.__file__),
        Path(ce_joint.__file__).with_suffix(".json"),
    ):
        result["sha256"][
            str(path.resolve().relative_to(Path(__file__).resolve().parents[2]))
        ] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def run(db):
    identity = source()
    if len(identity["affinity"]) != 2 or any(
        t != "1" for t in identity["threads"].values()
    ):
        raise RuntimeError("pin two cores with one thread per math library")
    joint = json.loads(Path(ce_joint.__file__).with_suffix(".json").read_text())
    control = joint["hosts"][_BASIS]["results"][_AUX]["predictions"][str(_NS)]
    runs = []
    for method in ("batch", "serial", "serial", "batch", "batch", "serial"):
        row = calculate(db, method)
        if row["reference"] != joint["ions"][str(_NS)]["reference"] or not np.allclose(
            row["mean_field"]["bands_cm1"], control["bands_cm1"], rtol=0, atol=1e-6
        ):
            raise ArithmeticError("different joint endpoint")
        row["error"] = compare(row, runs[0] if runs else row)
        runs.append(row)
        print(
            method, row["wall_s"], row["relaxation"]["wall_s"], row["error"], flush=True
        )
    if source() != identity:
        raise RuntimeError("source changed")
    return dict(
        source=identity,
        ns=_NS,
        orbital_basis=_BASIS,
        auxiliary=_AUX,
        runs=runs,
        load_ok=max(max(r["load"]) for r in runs) < 16,
    )


if __name__ == "__main__":
    import sys

    result = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
