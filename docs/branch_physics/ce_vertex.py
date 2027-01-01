"""Differential Ce:YAG attachment benchmark, no fit and no experimental anchoring.

Use a single atomic calculation for each complete run. The dynamic vertex,
bare second order, and constrained attachment relaxation are alternatives.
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

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_gamma,
    ce_host,
    ce_ion,
    ce_modes,
    ce_project,
    ce_relax,
    ce_sox,
    ce_tdhf,
    transfer,
)


def _response(mf, active, bath, split, diagnose):
    """Keep separate gas and embedded self-energies, including their signs."""
    direct, vertex, static, report = ce_gamma.terms(
        mf,
        active,
        bath=bath,
        radius=0.75 if bath is not None else None,
        split=split,
        dyson=diagnose,
    )
    terms = dict(dynamic=direct, vertex=vertex, static=static)
    if diagnose:
        terms["dyson"] = np.asarray(report.pop("dyson_Ha"))
        coh, sex, report["zero"] = ce_tdhf.terms(
            mf, active, bath=bath, onset=bath is not None
        )
        report["zero_error_Ha"] = float(np.max(abs(static - coh - sex)))
        if not report["zero_error_Ha"] < 1e-10:
            raise ArithmeticError("static limit of the coupled response failed")
        terms["bare"], terms["exchange"], report["second_order"] = ce_sox.terms(
            mf, active
        )
    report["centroids_cm1"] = {k: ce_host._summary(v) for k, v in terms.items()}
    return terms, report


def _bands(cluster, active, orbs, bsp, h):
    e, v = np.linalg.eigh(h)
    if not np.allclose(e[1::2], e[::2], rtol=0, atol=1e-11):
        raise ArithmeticError("broken Kramers degeneracy")
    d = np.sum(abs(v[14:]) ** 2, axis=0)
    if max(d[:14]) >= 0.5 or min(d[14:]) <= 0.5 or min(np.diff(e[::2])) < 1e-11:
        raise ArithmeticError("ambiguous 4f and 5d assignment")
    return dict(
        bands_cm1=((e[14::2] - e[0]) * HARTREE_CM1).tolist(),
        oscillator_strength=ce_project.dipole_strength(cluster, active, orbs, bsp, h),
        min_d_weight=float(d[14:].min()),
        max_ground_d_weight=float(d[:2].max()),
    )


def embedded(gas, cluster, bath, atom, *, split, diagnose):
    """Apply exactly the same subtraction and optical operators on each geometry."""
    orbs, bsp, diag = atom
    cg, cc, parts, proj = ce_project.project(gas, cluster)
    active, dress = ce_host.dress(cluster, cc)
    fc = cluster.get_fock()
    field = sum(parts.values()) + (active.T @ fc @ active - cc.T @ fc @ cc)
    a, gas_report = _response(gas, cg, None, False, diagnose)
    b, cluster_report = _response(cluster, active, bath, split, diagnose)
    diff = {k: b[k] - a[k] for k in a}
    t2 = perf_counter()
    methods = dict(
        mean_field=field,
        static=field + diff["static"],
        dynamic=field + diff["dynamic"],
        gamma=field + diff["dynamic"] + diff["vertex"],
    )
    if diagnose:
        methods.update(
            second_order=field + diff["bare"] + diff["exchange"],
            dyson=field + diff["dyson"],
        )
    h = {k: np.diag(diag) + ce_project.lift(op, orbs, bsp) for k, op in methods.items()}
    routes = {k: _bands(cluster, active, orbs, bsp, m) for k, m in h.items()}
    relaxation = {}
    if diagnose:
        de, relaxation = ce_relax.shifts(
            gas, cluster, cg, active, orbs, bsp, h["mean_field"], bath=bath
        )
        relaxation["differential_Ha"] = de.tolist()
        bands = (
            np.array(routes["mean_field"]["bands_cm1"][:2])
            + (de[1:] - de[0]) * HARTREE_CM1
        )
        routes["relaxed"] = dict(
            bands_cm1=bands.tolist(), assignment="fixed mean-field pairs"
        )
    return t2, dict(
        projection=proj,
        hybridization=dress,
        gas=gas_report,
        cluster=cluster_report,
        differential_Ha={k: v.tolist() for k, v in diff.items()},
        increments_cm1={k: ce_host._summary(v) for k, v in diff.items()},
        relaxation=relaxation,
        routes=routes,
    )


def score(ion, db):
    """Verify all gas line identities after prediction, before scoring."""
    obs = transfer.observations(db)
    for key, line in ion["lines"].items():
        if abs(1e7 / line["measured_nm"] - obs["asd-ce-3-" + key]) > 1e-8:
            raise ValueError("gas records changed")
    return obs


def evaluate(db, *, basis="def2-svp", split=True, diagnose=True):
    """From independent ground states through lab scoring, including worker lifetime."""
    if basis not in ("def2-svp", "6-31g") or (
        not split and (diagnose or basis != "6-31g")
    ):
        raise ValueError("dense control requires 6-31g without additional diagnostics")
    load = os.getloadavg()[0]
    cpu = os.times()
    start = perf_counter()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        future = pool.submit(ce_ion.solve, 50, 16, 800.0)
        gas, ref, env = ce_host.environment(True, True, basis)
        cluster, bath, env["bath"] = ce_modes.polarize(ref, 0.75)
        orbs, bsp, diag, ion = future.result()
    t1 = perf_counter()
    t2, output = embedded(
        gas, cluster, bath, (orbs, bsp, diag), split=split, diagnose=diagnose
    )
    obs = score(ion, db)
    for record in output["routes"].values():
        record.update(transfer._score_pair(record["bands_cm1"], obs))
    end = os.times()
    timing = dict(
        load=[load, os.getloadavg()[0]],
        ground_states_s=t1 - start,
        projection_and_response_s=t2 - t1,
        wall_s=perf_counter() - start,
        cpu_with_child_s=sum(end[:4]) - sum(cpu[:4]),
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return dict(
        basis=basis,
        split=split,
        diagnose=diagnose,
        environment=env,
        ion=ion,
        **output,
        timing=timing,
    )


def provenance():
    source = ce_host.provenance()
    path = Path(__file__).with_name("ce_host.json")
    if source["sha256"] != json.loads(path.read_text())["source"]["sha256"]:
        raise RuntimeError("rebuild the host reference from these sources first")
    source["baseline"] = "caff1f57f5ae3402cf578637206021de47aefda5"
    for name in [
        "host.json",
        "vertex.py",
        "modes.py",
        "roots.py",
        "gamma.py",
        "sox.py",
        "relax.py",
        "tdhf.py",
    ]:
        script = path.with_name("ce_" + name)
        source["sha256"][str(script.relative_to(path.parents[2]))] = hashlib.sha256(
            script.read_bytes()
        ).hexdigest()
    return source


def _match(row, base):
    if (
        row["ion"]["reference"] != base["gas_reference"]
        or row["ion"]["lines"] != base["lines"]
    ):
        raise ArithmeticError("changed atomic reference")
    for k in ["bands_cm1", "oscillator_strength"]:
        ref = base["routes"]["mean_field"][k]
        if not np.allclose(
            row["routes"]["mean_field"][k],
            ref,
            atol=1e-6 if k == "bands_cm1" else 1e-10,
            rtol=0,
        ):
            raise ArithmeticError("mean field changed")


def _compare(row, ref):
    def error(a, b):
        return float(np.max(abs(np.array(a) - b)))

    def worst(k):
        return max(
            error(r[k], ref["routes"][method][k]) for method, r in row["routes"].items()
        )

    op = max(
        error(x, ref["differential_Ha"][k]) for k, x in row["differential_Ha"].items()
    )
    bands = worst("bands_cm1")
    strength = worst("oscillator_strength")
    if not (op < 1e-10 and bands < 1e-6 and strength < 1e-10):
        raise ArithmeticError("dense and symmetry-resolved results differ")
    return dict(operator_Ha=op, bands_cm1=bands, oscillator_strength=strength)


def run(db):
    source = provenance()
    if len(source["affinity"]) != 2 or any(
        v != "1" for v in source["threads"].values()
    ):
        raise RuntimeError("pin two cores with one thread per library")
    reference = json.loads(Path(__file__).with_name("ce_host.json").read_text())[
        "results"
    ]
    results = {}
    timings = []
    # Cold first pair reported separately. Subsequent two pairs reverse order.
    for mode in "SDDSSD":
        row = evaluate(db, basis="6-31g", split=mode == "S", diagnose=False)
        _match(row, reference["small"])
        results.setdefault(mode, row)
        record = dict(
            mode=mode,
            **row["timing"],
            modes_s=row["cluster"]["wall_s"],
            error=_compare(row, results["S"]),
        )
        timings.append(record)
        print(record, flush=True)
    for key, basis in [("small", "6-31g"), ("svp", "def2-svp")]:
        row = evaluate(db, basis=basis)
        _match(row, reference[key])
        results[key] = row
        print(
            key,
            row["timing"],
            {m: r["bands_cm1"][:2] for m, r in row["routes"].items()},
            flush=True,
        )
    if provenance() != source:
        raise RuntimeError("source changed during run")
    return dict(
        source=source,
        results=results,
        timings=timings,
        load_ok=max(
            max(r["load"]) for r in timings + [t["timing"] for t in results.values()]
        )
        < 16,
    )


if __name__ == "__main__":
    import sys

    result = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
