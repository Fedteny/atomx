"""Joint orbital/CSF relaxation and full low-root controls in compensated YAG."""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import (
    ce_bright,
    ce_coherent,
    ce_defect,
    ce_mg,
    ce_orbital,
    ce_response_block,
    ce_structure,
    ce_tdhf,
    ce_valence,
)
from scripts.experimental_sources import ce_mg as lab

CASES = (
    ("octahedral", False, "def2-svp"),
    ("tetrahedral", False, "def2-svp"),
    ("octahedral", True, "def2-svp"),
    ("tetrahedral", True, "def2-svp"),
    ("octahedral", True, "def2-tzvp"),
)


def identity():
    out = ce_mg.identity()
    root = Path(__file__).resolve().parents[2]
    out["baseline"] = "f914803b490520d852a0b61feebd0be9229e9a23"
    for item in (
        __file__,
        ce_orbital.__file__,
        ce_response_block.__file__,
        ce_valence.__file__,
        Path(ce_valence.__file__).with_suffix(".json"),
        ce_tdhf.__file__,
    ):
        path = Path(item).resolve()
        out["sha256"][str(path.relative_to(root))] = ce_structure.sha(path)
    out["geometry_case"] = "see case, ce_structure and ce_valence"
    return out


def dense(mf, active, bath):
    occ, vir, gaps, ph, _, _ = ce_tdhf._pairs(mf, active, bath)
    dipole = (occ.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ vir).reshape(
        3, gaps.size
    )
    return ce_bright._interacting(
        mf,
        occ,
        vir,
        gaps,
        ph,
        96,
        dipole,
        ce_bright._projectors(mf, active, occ, vir),
        exchange=True,
    )


def compare(row, ref, density, exact):
    """Compare ordered multiplets, including the phase-free isolated bright root."""
    a, b = row["lines"], ref["lines"]

    def order(lines):
        return [(x["first_root"], x["multiplicity"]) for x in lines]

    if (
        order(a) != order(b)
        or row["n_roots"] < 96
        or ref["n_roots"] != row["n_roots"]
        or row["first_bright_ct"]["first_root"] != ref["first_bright_ct"]["first_root"]
    ):
        raise ArithmeticError("root count, multiplicity or branch changed")
    errors = {}
    for field, tol in (
        ("energy_eV", 1e-8),
        ("f_tensor", 1e-9),
        ("oxygen_p_to_4f", 1e-7),
        ("oscillator_strength", 1e-10),
    ):
        x, y = [np.array([item[field] for item in lines]) for lines in (a, b)]
        errors[field] = float(np.max(abs(x - y)))
        if not errors[field] < tol:
            raise ArithmeticError((field, errors[field]))
    errors["density"] = min(np.linalg.norm(density + s * exact) for s in (-1, 1))
    errors["total_f"] = abs(row["all_mode_f"] - ref["all_mode_f"])
    if not (errors["density"] < 1e-8 and errors["total_f"] < 1e-9):
        raise ArithmeticError(errors)
    return errors


def case(index):
    if index not in range(len(CASES)):
        raise ValueError("unknown case")
    source = identity()
    if len(source["affinity"]) != 1 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin one CPU and one thread")
    t, cpu, load = perf_counter(), process_time(), os.getloadavg()[0]
    key, bvs, basis = CASES[index]
    mf, active, bath, env = ce_defect.solve(key, constrained=bvs, oxygen_basis=basis)
    print("ground", perf_counter() - t, flush=True)
    o, v, d, r = ce_response_block.response(mf, active, bath)
    print("TDHF", r["first_bright_ct"]["energy_eV"], flush=True)
    result = dict(source=source, case=CASES[index], environment=env, response=r)
    for k in (3, 2):
        row = ce_orbital.evaluate(mf, o, v, d, bath=bath, pairs=k)
        result[f"joint{k}"] = row
        result[f"ground_to_joint{k}_s"] = perf_counter() - t
        print("joint", k, row["relaxed_eV"], flush=True)
    if basis == "def2-svp":
        t1 = perf_counter()
        result["frozen3"] = ce_coherent.evaluate(
            mf, o, v, d, bath=bath, pairs=3, optimize_coefficients=True
        )
        result["frozen3_s"] = perf_counter() - t1
        ref, exact = dense(mf, active, bath)
        result["dense"] = ref
        result["delta"] = compare(r, ref, d, exact)
        print(result["delta"], flush=True)
    if source != identity():
        raise RuntimeError("source changed")
    return dict(
        result,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
    )


def combine(folder, db):
    rows = []
    obs = lab.read(db)["ct"]
    edge = 1e7 / obs["nm"] * HARTREE_EV / HARTREE_CM1
    current = json.loads(json.dumps(identity()))
    for i, setting in enumerate(CASES):
        row = json.loads((Path(folder) / f"ct{i}.json").read_text())
        source = row["source"]
        if tuple(row["case"]) != setting or source != dict(
            current, affinity=source["affinity"]
        ):
            raise ValueError("inconsistent record")
        delta = {
            k: row[k]["relaxed_eV"] - edge
            for k in ("joint2", "joint3", "frozen3")
            if k in row
        }
        delta["tdhf"] = row["response"]["first_bright_ct"]["energy_eV"] - edge
        row["minus_onset_eV"] = delta
        rows.append(row)
    return dict(observation=obs, onset_eV=edge, results=rows)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[4], combine(sys.argv[2], sys.argv[3]))
    else:
        ce_structure.dump(sys.argv[2], case(int(sys.argv[1])))
