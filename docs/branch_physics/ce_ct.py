"""Compensated Ce IV oxide charge transfer. Never score it as Ce III 4f -> 5d."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_bright, ce_compensation, ce_joint, ce_singlet
from scripts.experimental_sources import ce_mg

# A nearest octahedral site is the primary structural hypothesis. No
# population average over inequivalent defects is implied by this set.
CASES = {
    "Mg_oct": {},
    "Al_oct": dict(species="Al"),
    "Mg_tet": dict(coordination="tetrahedral"),
    "Al_tet": dict(coordination="tetrahedral", species="Al"),
    "Mg_parent": dict(exafs=False),
    "Mg_weigend": dict(aux="weigend"),
}
NROOTS = 96


def provenance():
    source = ce_joint.provenance()
    # Record the actual geometry in each row. The attachment control in
    # ce_joint used a different, Ce(III)-specific first coordination shell.
    for key in ("oxygen_A", "geometry_case", "angular_cap", "cutoff_Ha"):
        source.pop(key)
    for file in (
        __file__,
        ce_compensation.__file__,
        ce_bright.__file__,
        ce_singlet.__file__,
        ce_mg.__file__,
        ce_mg.FACTS,
        Path(ce_joint.__file__).with_suffix(".json"),
    ):
        path = Path(file).resolve()
        source["sha256"][str(path.relative_to(Path(__file__).resolve().parents[2]))] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
        )
    source["model"] = "Ce(IV), singlet excitation of the N=106 closed shell"
    return source


def compare(response, reference):
    """A line vs published onset discrepancy. No assignment of an experimental threshold."""
    result = {}
    for method in ("independent", "rpa", "tdhf"):
        data = response[method]
        line = data["first_bright_ct"]
        result[method] = dict(
            first_bright_minus_edge_eV=None
            if line is None
            else line["energy_eV"] - reference,
            covers_edge=data["lines"][-1]["energy_eV"] > reference,
            f_below_edge=sum(
                r["oscillator_strength"]
                for r in data["lines"]
                if r["oxygen_p_to_4f"] >= response["minimum_ct_weight"]
                and r["energy_eV"] <= reference
            )
            if data["lines"][-1]["energy_eV"] > reference
            else None,
        )
    specific = response["state_specific"]
    if specific["status"] == "fixed NTO pair":
        result["relaxed_minus_edge_eV"] = specific["relaxed_eV"] - reference
    return result


def _one(case, db):
    load = os.getloadavg()[0]
    start, cpu = perf_counter(), process_time()
    mf, active, bath, env = ce_compensation.solve(**CASES[case])
    val = ce_bright.evaluate(
        mf,
        active,
        bath,
        nroots=NROOTS,
        on_bright=partial(ce_singlet.evaluate, bath=bath, compare_clamped=True),
    )
    edge = ce_mg.read(db)["ct"]["nm"]
    discrepancy = compare(val, 1.0e7 / edge * HARTREE_EV / HARTREE_CM1)
    return dict(
        environment=env,
        response=val,
        comparison=discrepancy,
        coords_bohr=mf.mol.atom_coords().tolist(),
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
    )


def band_check(records):
    """Score the two Ce3+ bands for each existing joint-convergence point."""
    y = np.array([1.0e7 / records[k]["nm"] for k in ("5d1", "5d2")])
    return dict(
        observed_cm1=y.tolist(),
        relative={
            name: (np.asarray(pred["bands_cm1"][:2]) / y - 1).tolist()
            for name, pred in records_for_ions()
        },
    )


def records_for_ions():
    path = Path(ce_joint.__file__).with_suffix(".json")
    joint = json.loads(path.read_text())
    if joint["source"]["sha256"] != ce_joint.provenance()["sha256"]:
        raise ValueError("rebuild the matched joint series first")
    for basis, host in joint["hosts"].items():
        for aux, calculation in host["results"].items():
            for ns, pred in calculation["predictions"].items():
                yield f"{basis}/{aux}/{ns}", pred


def run(db):
    source = provenance()
    if (
        any(i != "1" for i in source["threads"].values())
        or len(source["affinity"]) != 3
    ):
        raise RuntimeError("pin three cores and a single thread per calculation")
    start, cpu = perf_counter(), os.times()
    results = {}
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = {key: pool.submit(_one, key, db) for key in CASES}
        for key, job in tasks.items():
            row = job.result()
            results[key] = row
            print(key, row["wall_s"], row["comparison"], flush=True)
    lab = ce_mg.read(db)
    bands = band_check(lab)
    end = os.times()
    timing = dict(
        wall_s=perf_counter() - start,
        cpu_with_children_s=sum(end[:4]) - sum(cpu[:4]),
        load_ok=max(max(r["load"]) for r in results.values()) < 16,
    )
    if source != provenance():
        raise RuntimeError("input changed during measurement")
    return dict(
        source=source,
        experiment=lab,
        CeIII=bands,
        CeIV_edge_eV=1.0e7 / lab["ct"]["nm"] * HARTREE_EV / HARTREE_CM1,
        CeIV=results,
        timing=timing,
    )


if __name__ == "__main__":
    import sys

    output = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as out:
        json.dump(output, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")
