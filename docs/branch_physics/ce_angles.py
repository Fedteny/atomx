"""Oxygen geometry controls independent of the Ce:YAG band measurements.

Use local A/B/C structures on the host lattice. For the direction-only
experiment, use the absolute directions of B, C, E at the measured radii.
Do not substitute the full DFT lattice into the experimental host.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.spatial.distance import cdist

from docs.branch_physics import (
    ce_cage,
    ce_environment,
    ce_host,
    ce_ion,
    ce_modes,
    ce_project,
    ce_vertex,
    transfer,
)

CASES = ("control", "B_dir", "C_dir", "E_dir", "A", "B", "C")


def geometry(case):
    """Displace QM oxygen, keeping the original Ewald exclusions and atom order."""
    if case not in CASES:
        raise ValueError("unsupported local geometry")
    local = len(case) == 1
    cell, sites, q, old, new, atoms = ce_host.geometry(not local)
    if local:
        new[:8] = ce_cage.oxygen(case)
    elif case != "control":
        direction = ce_cage.oxygen(case[0])
        new[:8] = (
            direction
            * (np.linalg.norm(new[:8], axis=1) / np.linalg.norm(direction, axis=1))[
                :, None
            ]
        )
    return cell, sites, q, old, new, atoms


def evaluate(case, atom, *, basis="def2-svp", screen=False):
    """Run all geometry-dependent stages. No band position enters the calculation."""
    start = perf_counter()
    shape = geometry(case)
    cell, sites, q, old, new, atoms = shape
    mol = ce_environment.molecule(new[:8], oxygen_basis=basis)
    boundary = ce_host.cation_field(mol, atoms[8:], old[8:], new[8:])
    xyz = mol.atom_coords()
    potential = 3 * (1 / cdist(xyz, new[8:]) - 1 / cdist(xyz, old[8:])).sum(axis=1)
    gas, ref, env = ce_environment.solve(
        cell,
        sites,
        q,
        new[:8],
        original_cage=old[:8],
        boundary=boundary,
        boundary_sites=potential,
        oxygen_basis=basis,
    )
    cluster, bath, env["bath"] = ce_modes.polarize(ref, 0.75, geometry=shape)
    _, cc, parts, proj = ce_project.project(gas, cluster)
    active, dress = ce_host.dress(cluster, cc)
    fc = cluster.get_fock()
    parts["hybridization"] = active.T @ fc @ active - cc.T @ fc @ cc
    orbs, bsp, diag = atom
    h = np.diag(diag) + ce_project.lift(sum(parts.values()), orbs, bsp)
    bands = ce_vertex._bands(cluster, active, orbs, bsp, h)
    row = dict(
        geometry=case,
        oxygen_A=(new[:8] * ce_host.ANGSTROM).tolist(),
        environment=env,
        projection=proj,
        hybridization=dress,
        increments_cm1={k: ce_host._summary(v) for k, v in parts.items()},
        mean_field=bands,
        wall_s=perf_counter() - start,
    )

    if screen:
        before = perf_counter()
        _, extra = ce_vertex.embedded(
            gas, cluster, bath, atom, split=True, diagnose=True
        )
        if extra["routes"].pop("mean_field") != bands:
            raise ArithmeticError("mean-field frame changed between diagnostics")
        row["screened"] = extra
        row["additional_wall_s"] = perf_counter() - before
    return row


def provenance():
    source = ce_vertex.provenance()
    for module in (ce_cage.__file__, __file__):
        path = Path(module).resolve()
        source["sha256"][str(path.relative_to(path.parents[2]))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    source["local_structure"] = dict(
        doi="10.1007/s00214-015-1639-1", table="IV", host="YAG"
    )
    return source


def run(db):
    source = provenance()
    if (
        any(t != "1" for t in source["threads"].values())
        or len(source["affinity"]) != 1
    ):
        raise RuntimeError("pin a single core and one thread per library")
    load = os.getloadavg()[0]
    start, cpu = perf_counter(), process_time()
    orbs, bsp, diag, ion = ce_ion.solve(50, 16, 800.0)
    results = {}
    for case in CASES:
        row = evaluate(case, (orbs, bsp, diag), screen=case == "B_dir")
        print(case, row["wall_s"], row["mean_field"]["bands_cm1"][:2], flush=True)
        results[case] = row
    obs = ce_vertex.score(ion, db)
    base = json.loads(Path(ce_host.__file__).with_suffix(".json").read_text())[
        "results"
    ]["svp"]
    ce_vertex._match(
        dict(ion=ion, routes=dict(mean_field=results["control"]["mean_field"])), base
    )
    for r in results["B_dir"]["screened"]["routes"].values():
        r.update(transfer._score_pair(r["bands_cm1"], obs))
    for row in results.values():
        r = row["mean_field"]
        r.update(transfer._score_pair(r["bands_cm1"], obs))
    timing = dict(
        load=[load, os.getloadavg()[0]],
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if provenance() != source:
        raise RuntimeError("source changed during measurement")
    return dict(source=source, ion=ion, results=results, timing=timing)


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
