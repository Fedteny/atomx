"""Audit paired Ce(III) periodic relaxations and then score the two spectra.

No subtraction of optical increments across force models. The two explicitly
unconstrained spectra are controls for the geometry prior. Neither the film
strain nor any antisite population is known from its two reported maxima.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_defect_relax as relax,
)
from docs.branch_physics import (
    ce_defect_relax_optics as optics,
)
from docs.branch_physics import (
    ce_defect_relax_valence as constraint,
)
from docs.branch_physics import (
    ce_outer,
    ce_precision,
    ce_strain,
    ce_strain_report,
    ce_weight,
)
from docs.branch_physics import (
    ce_structure as base,
)

CONTROLS = ("efg", "free")
HERE = ce_outer.HERE
FILE = HERE / "ce_defect_relax.json"


def read(path):
    return json.loads(path.read_bytes())


def plain(x):
    return json.loads(json.dumps(x, allow_nan=False))


def cells(folder):
    """Reconstruct all parent identities and audit allowed displacement spaces."""
    inputs = read(folder / "input.json")
    if inputs != plain(relax.prepare()) or inputs != read(folder / "ce3/input.json"):
        raise ValueError("changed fixed-cell specifications")
    raw, charged = {}, {}
    for key, case in inputs["cases"].items():
        name = f"cells/{key}.json"
        a, b = read(folder / name), read(folder / "ce3" / name)
        s = a["source"]
        c = b["constraint"]
        if not (
            s == b["source"]
            and s["input_sha256"] == base.sha(folder / "input.json")
            and s["sha256"] == base.sha(relax.__file__)
            and s["weights_sha256"] == read(relax.PARENT)["source"]["weights_sha256"]
            and b["parent_sha256"] == base.sha(folder / name)
            and c["code_sha256"] == base.sha(constraint.__file__)
            and c["sums_sha256"] == base.sha(constraint.ce_valence.__file__)
            and c["parameters_A"] == list(constraint.ce_valence.PARAM["Ce3"])
        ):
            raise ValueError("changed raw or constrained structure source")
        x = relax.validate(a, case)
        if abs(constraint.Cage(case).audit(x)[0] - b["initial_valence"]) > 1e-10:
            raise ArithmeticError("changed unconstrained valence")
        constraint.checked(case, b)
        raw[key], charged[key] = a, b
    return raw, charged


def check_optics(row, key, structure, ref):
    case = relax.inputs(key)
    e = optics.embedding(case, structure)
    ground = row["ground"]
    outer = ground["exterior"]
    old = ref["variants"][0]
    if not (
        key == row["key"]
        and plain(e.info) == row["structure"]
        and ground["d2"] == e.d2
        and row["basis"] == ref["basis"]
        and row["aux"] == ref["aux"]
        and row["radial_sha"] == ref["radial_sha"]
        and row["ion_reference"] == ref["ion_reference"]
        and all(
            outer[k] == old["exterior"][k]
            for k in ("count", "basis", "primitive_sha256", "orbital_Ha")
        )
        and all(
            ground[k]["basis_sha256"] == old["ground"][k]["basis_sha256"]
            for k in ("host", "gas", "ghost")
        )
    ):
        raise ValueError("changed sites, basis or Hamiltonian")
    if not (
        ground["host"]["dipole_residual"] < 1e-10
        and ground["host"]["oxygen_count"] == 160
        and outer["defect"] < 1e-10
        and abs(outer["electrons"] - 320) < 1e-9
        and all(
            ground[k]["electrons"] == n and ground[k]["gradient_Ha"] < 1e-10
            for k, n in (("host", 106), ("ghost", 26), ("gas", 26))
        )
        and all(
            ground[k]["fock_error_Ha"] < 1e-8 and ground[k]["energy_error_Ha"] < 1e-8
            for k in ("host", "ghost")
        )
        and row["replay"]["bands_cm1"] < 1e-7
        and row["replay"]["oscillator_strength"] < 1e-10
    ):
        raise ArithmeticError("ground-state or dipole replay failed")


def cage_strain(reference, actual, macroscopic):
    """Geometric diagnostic from eight labeled Ce-relative bonds in Å.

    The least-squares map never enters the spectrum. Use principal stretches
    to remove rigid rotations, then retain the residual beyond any homogeneous
    local transformation. A defect can distort the cage even at fixed cell.
    """
    if (
        reference.shape != (8, 3)
        or actual.shape != (8, 3)
        or macroscopic.shape != (3, 3)
    ):
        raise ValueError("expected two eight-bond cages and a cell map")
    t, _, rank, _ = np.linalg.lstsq(reference, actual, rcond=None)
    if rank != 3 or np.linalg.det(t) <= 0:
        raise ValueError("singular or inverted cage")
    residual = actual - reference @ t
    if np.linalg.norm(reference.T @ residual) > 1e-10:
        raise ArithmeticError("non-stationary linear cage map")

    def rms(r):
        return float(np.linalg.norm(r) / np.sqrt(8))

    return dict(
        local_map=t.T.tolist(),
        principal_strains=(np.linalg.svd(t, compute_uv=False) - 1).tolist(),
        volume_ratio=float(np.linalg.det(t)),
        from_macroscopic_rms_A=rms(actual - reference @ macroscopic.T),
        nonaffine_rms_A=rms(residual),
    )


def local_strains(charged):
    """Compare with the same composition, using only relaxed atomic sites."""

    def bonds(k):
        case = relax.inputs(k)
        x = np.array(charged[k]["positions_A"])
        return x[case["region"][:8]] - x[case["center"]]

    result = {}
    for key in (*ce_strain.NORMALS, "antisite_a", "antisite_b"):
        other = "free" if key in ce_strain.NORMALS else "efg"
        case = relax.inputs(key)
        ref = relax.inputs(other)
        if case["region"] != ref["region"] or case["meta"] != ref["meta"]:
            raise ValueError("different coordination, composition or orientation")
        f = np.linalg.solve(ref["cell_A"], case["cell_A"]).T
        result[key] = dict(reference=other, **cage_strain(bonds(other), bonds(key), f))
    return result


def radial_bound(charged):
    """Jensen bound at fixed valence. The EXAFS reference is a different specimen."""
    r0, b = constraint.ce_valence.PARAM["Ce3"]
    reference = np.concatenate(
        [np.full(n, r) for label, n, r in optics.ce_host.SHELLS if label == "O"]
    )
    if reference.shape != (8,):
        raise ValueError("expected the CeO8 structural reference")
    floor = r0 + b * np.log(8 / 3)
    means = {}
    for key, row in charged.items():
        case = relax.inputs(key)
        x = constraint.checked(case, row)
        radii = np.linalg.norm(x[case["region"][:8]] - x[case["center"]], axis=1)
        means[key] = float(radii.mean())
        if means[key] < floor - 1e-10:
            raise ArithmeticError("mean below the eight-bond valence floor")
    return dict(
        reference_doi="10.1021/cm401598n",
        reference_sample="Y2.91Ce0.09Al5O12, 295 K",
        reference_mean_A=float(reference.mean()),
        reference_valence=float(np.exp((r0 - reference) / b).sum()),
        valence_three_minimum_mean_A=float(floor),
        relaxed_mean_A=means,
    )


def score(rows, controls, original, measurements, areas):
    sites = {k: rows[k] for k in ce_strain.NORMALS}
    bands = {k: r["bands"] for k, r in rows.items()}
    bands.update(
        coherent=ce_strain_report.average(sites),
        normal_incidence=ce_strain_report.average(sites, transverse=True),
    )
    bands.update({"raw_" + k: r["bands"] for k, r in controls.items()})
    ratios = {k: v["ratio"] for k, v in areas["backgrounds"].items()}
    results = {}
    for name, b in bands.items():
        key = name.removeprefix("raw_")
        old = original["scores"][key]
        target = old["sample"]
        ref = ce_precision.score(b["bands_cm1"], *measurements)[target]
        if ref["observed_cm1"] != old["observed_cm1"]:
            raise ValueError("changed specimen or transition assignment")
        e = b["bands_cm1"][:2]
        ratio = ce_weight.ratio(b)
        result = dict(
            sample=target,
            **ref,
            bands_cm1=e,
            oscillator_strength=b["oscillator_strength"][:2],
            ratio=ratio,
            shift_from_previous_cm1=np.subtract(e, old["bands_cm1"]).tolist(),
            both_within_one_percent=max(map(abs, ref["relative"])) <= 0.01,
        )
        if target == "film":
            result["relative_area_error"] = {
                k: ratio / z - 1 for k, z in ratios.items()
            }
        results[name] = result

    def difference(a, b):
        return np.subtract(results[a]["bands_cm1"], results[b]["bands_cm1"]).tolist()

    gap = {k: difference("efg", k) for k in ("free", "coherent", "normal_incidence")}
    gap["unconstrained_free"] = difference("raw_efg", "raw_free")
    gap["observed"] = np.subtract(
        results["efg"]["observed_cm1"], results["free"]["observed_cm1"]
    ).tolist()
    shifts = {key: difference(key, "efg") for key in ("antisite_a", "antisite_b")}
    return dict(
        scores=results,
        efg_minus_film_cm1=gap,
        defect_minus_efg_cm1=shifts,
        film_area=ratios,
    )


def report(gas, db, folder):
    t = perf_counter()
    source = plain(optics.identity())
    panel = read(HERE / "ce_ionpanel.json")
    original = read(HERE / "ce_strain.json")
    for key, sha in original["source"]["sha256"].items():
        if base.sha(ce_outer.ROOT / key) != sha:
            raise ValueError("baseline input drift")
    refs = {
        r["structure"]["geometry"]: r for r in panel["rows"] if r["index"] in (8, 9)
    }
    raw, charged = cells(folder)
    rows, controls = {}, {}
    for specs, out, root, structures in (
        (CONTROLS, controls, folder, raw),
        (relax.CASES, rows, folder / "ce3", charged),
    ):
        for key in specs:
            row = read(root / f"{key}.json")
            if row.pop("source") != source or row["structure_sha256"] != base.sha(
                root / "cells" / f"{key}.json"
            ):
                raise ValueError("different optical source or structural endpoint")
            check_optics(row, key, structures[key], refs[row["structure"]["geometry"]])
            out[key] = row
    _, ion = ce_outer.restore(gas)
    if (
        rows["efg"]["radial_sha"] != base.sha(gas / "radial.npz")
        or rows["efg"]["ion_reference"] != ion["reference"]
    ):
        raise ValueError("different radial snapshot")
    # Measurements are only read after completing and auditing all predictions.
    measurements = ce_outer.studies(db, ion)
    areas = ce_weight.report(db)
    scans = original["scans"]
    if not (
        len(set(scans.values())) == 2
        and areas["scan_id"] == scans["film"]
        and all(
            measurements[1][k][j]["metadata"]["scan_id"] == scan
            for k, scan in scans.items()
            for j in ("5d1", "5d2")
        )
    ):
        raise ValueError("changed film curve or scan identities")
    outcome = score(rows, controls, original, measurements, areas)
    outcome["radial_bound"] = radial_bound(charged)
    outcome["local_strains"] = local_strains(charged)
    source["sha256"].update(original["source"]["sha256"])
    for file in (__file__, constraint.__file__):
        p = Path(file).resolve()
        source["sha256"][str(p.relative_to(ce_outer.ROOT))] = base.sha(p)
    clocks = [
        read(path) for path in sorted((folder / "ce3/cells").glob("clock_*.json"))
    ]
    if sorted(k for c in clocks for k in c["keys"]) != sorted(relax.CASES):
        raise ValueError("incomplete constraint timing")
    structure_clock = read(folder / "cells/clock.json")
    timing = dict(
        unconstrained=structure_clock,
        constrained=clocks,
        optics_s=sum(r["wall_excluding_structure_and_gas_s"] for r in rows.values()),
        optical_controls_s=sum(
            r["wall_excluding_structure_and_gas_s"] for r in controls.values()
        ),
        replay_and_scoring_s=perf_counter() - t,
    )
    return dict(
        source=source,
        raw=raw,
        constrained=charged,
        rows=rows,
        controls=controls,
        scans=scans,
        timing=timing,
        **outcome,
    )


def unpack(dest):
    """Rehydrate the exact endpoints for replay without optional force packages."""
    saved = read(FILE)
    for key, sub in (("raw", dest), ("constrained", dest / "ce3")):
        (sub / "cells").mkdir(exist_ok=False, parents=True)
        base.dump(sub / "input.json", relax.prepare())
        for name, row in saved[key].items():
            case = relax.inputs(name)
            if key == "raw":
                relax.validate(row, case)
            else:
                constraint.checked(case, row)
            base.dump(sub / "cells" / f"{name}.json", row)
            if row["source"]["input_sha256"] != base.sha(sub / "input.json"):
                raise ValueError("changed structure generation")
    base.dump(dest / "cells/clock.json", saved["timing"]["unconstrained"])
    for clock in saved["timing"]["constrained"]:
        base.dump(dest / "ce3/cells" / f"clock_{clock['keys'][0]}.json", clock)
    cells(dest)


if __name__ == "__main__":
    if sys.argv[1] == "unpack":
        unpack(Path(sys.argv[2]))
    else:
        gas, db, folder, out = map(Path, sys.argv[1:])
        base.dump(out, report(gas, db, folder))
