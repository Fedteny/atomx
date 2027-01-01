"""Sensitivity to a wider RHF stencil in the same local potential.

Only the common scalar potential changes. Hold the central energy, external
force, electronic matrix derivatives, state basis, mass and E1 fixed.
No geometry, exponent or stencil is chosen by matching the outer points.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_anharmonic as anh,
)
from docs.branch_physics import (
    ce_ct_vib,
    ce_defect,
    ce_displaced,
    ce_environment,
    ce_joint,
    ce_structure,
    ce_valence,
)

OFFSETS = (-0.06, 0.06, -0.03, 0.03)
PRIOR = Path(anh.__file__).with_suffix(".json")


def _ground(folder, i):
    start, cpu = perf_counter(), process_time()
    tag, slot = divmod(i, 4)
    q = OFFSETS[slot]
    row = json.loads((folder / "ct_states.json").read_bytes())["results"][tag]
    file = folder / f"ct{tag}.npz"
    if ce_structure.sha(file) != row["sha256"] or row["constrained"] != bool(tag):
        raise ValueError("different orbital seed")
    with np.load(file) as data:
        g = data["ground"]
    case = json.loads(ce_defect.FILE.read_bytes())
    if tag:
        case = ce_valence.checked(
            json.loads(Path(ce_valence.__file__).with_suffix(".json").read_bytes())
        )
    shape, site = ce_defect.lattice(case, "octahedral")
    cell, sites, charges, excluded = shape[:4]
    lattice = ewald(
        [cell] * 3,
        sites,
        charges,
        np.vstack((np.zeros(3), excluded)),
        *ce_environment._EWALD,
    )
    trial = ce_ct_vib._shift(shape, q)
    mf, _, info = ce_ct_vib._reference(trial, site["site_index"], lattice, 2 * g @ g.T)
    audit = ce_joint._audit(mf, ce_joint.AUXILIARIES[1])
    if not (
        audit["basis_sha256"] == row["environment"]["stationary"]["basis_sha256"]
        and (audit["electrons"], audit["nao"], audit["naux"]) == (106, 181, 1166)
        and info["oxygen_count"] == 162
        and audit["gradient_Ha"] < 1e-8
    ):
        raise ArithmeticError("different wide-stencil ground state")
    print("ground", i, q, audit["gradient_Ha"], perf_counter() - start, flush=True)
    return dict(
        index=i,
        constrained=bool(tag),
        q_bohr=q,
        ground=audit,
        polarization=info,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
    )


def wider(case, points, prior):
    if (
        tuple(p["q_bohr"] for p in points) != OFFSETS
        or any(p["constrained"] != case["constrained"] for p in points)
        or prior["constrained"] != case["constrained"]
    ):
        raise ValueError("changed stencil or geometry")
    # Only the interpolation spacing changes. Preserve the actual derivative
    # of each operator, including the fine-stencil common balancing force.
    d = case["physical"]["derivatives"]
    data = dict(
        case,
        points=points,
        physical=dict(
            case["physical"], derivatives=[*d[:-1], dict(d[-1], step_bohr=0.03)]
        ),
    )
    row = anh.local(data)
    s = row["sticks"]
    old = prior["sticks"]
    row.update(
        points=points,
        first_shift_eV=s["energy_eV"][0] - old["energy_eV"][0],
        first_shift_f=s["linear_dipole_f"][0] - old["linear_dipole_f"][0],
        wide_minus_narrow=anh._check(s, old),
        coefficient4_amplification=16 / (24 * 0.03**4),
    )
    return row


def source(folder):
    src = ce_displaced.source(folder)
    if len(src["affinity"]) != 4 or set(src["threads"].values()) != {"1"}:
        raise ValueError("use four cores with serial kernels")
    src["sha256"].update(json.loads(PRIOR.read_bytes())["sha256"])
    for path in [PRIOR, Path(__file__).resolve()]:
        src["sha256"][str(path.relative_to(ce_displaced.ROOT))] = ce_structure.sha(path)
    for name, h in src["sha256"].items():
        if ce_structure.sha(ce_displaced.ROOT / name) != h:
            raise ValueError("changed input")
    return src


def run(folder):
    start, cpu = perf_counter(), os.times()
    src = source(folder)
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        points = list(pool.map(_ground, [folder] * 8, range(8)))
    ground_s = perf_counter() - start
    old = json.loads(PRIOR.read_bytes())
    parent = json.loads(anh.tail.ARCHIVE.read_bytes())
    rows = [
        wider(parent["results"][i], points[i * 4 : i * 4 + 4], old["results"][i])
        for i in range(2)
    ]
    controls = anh.controls(rows, json.loads(anh.CTRL.read_bytes()))
    if src != source(folder):
        raise ValueError("changed source")
    load.append(os.getloadavg()[0])
    return dict(
        source=src,
        results=rows,
        controls=controls,
        load=load,
        load_ok=max(load) < 16,
        ground_wall_s=ground_s,
        wall_s=perf_counter() - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
