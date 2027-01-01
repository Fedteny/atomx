"""Replay existing measurements only after the prescribed strain cases finish.

python -m docs.branch_physics.ce_strain_report GAS DB RUN OUT.json
RUN holds one JSON per key in ce_strain.CASES. Vertical stick centroids are
diagnostics for reported absorption maxima. The two background conventions
refer to a single acquisition, with no absolute cross-section claim.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_host,
    ce_outer,
    ce_precision,
    ce_strain,
    ce_structure,
    ce_survey,
    ce_weight,
)


def average(rows, *, transverse=False):
    """Preserve areas and first moments separately in each of five bands."""
    if set(rows) != set(ce_strain.NORMALS):
        raise ValueError("expected all three site classes")
    total = np.zeros(5)
    moment = np.zeros(5)
    for key, (normal, count) in ce_strain.NORMALS.items():
        row = rows[key]
        bands = row["bands"]
        if (
            list(normal) != row["structure"]["normal"]
            or count != row["structure"]["multiplicity"]
        ):
            raise ValueError("changed direction or site multiplicity")
        e = np.array(bands["bands_cm1"])
        f = np.array(bands["oscillator_strength"])
        g = np.array(row["normal_incidence"])
        p = np.array(row["parallel_to_normal"])
        if not (
            all(x.shape == (5,) and np.all(x >= 0) for x in (f, g, p))
            and np.allclose(2 * g + p, 3 * f, atol=1e-12, rtol=0)
        ):
            raise ArithmeticError("inconsistent polarization trace")
        ce_weight.ratio(bands)
        area = (count / 6) * (g if transverse else f)
        total += area
        moment += area * e
    if not np.all(total > 0):
        raise ValueError("dark merged branch")
    result = dict(
        bands_cm1=(moment / total).tolist(), oscillator_strength=total.tolist()
    )
    ce_weight.ratio(result)
    return result


def check(row, key, reference):
    shape, meta, swap = ce_strain.geometry(key)
    n, w = ce_strain.NORMALS.get(key, (None, 1))
    f = np.eye(3) if n is None else ce_strain.clamped(meta["cell_A"], n)
    s = row["structure"]
    if not (
        row["key"] == key
        and all(s[k] == v for k, v in meta.items())
        and s["multiplicity"] == w
        and s["normal"] == (list(n) if n is not None else None)
        and np.array_equal(s["F"], f)
        and np.array_equal(s["local_A"], shape[4] @ f.T * ce_host.ANGSTROM)
        and s["cation_order"] == ce_strain.cations(shape, swap)
        and s["site_sha256"]
        == hashlib.sha256(
            np.hstack([shape[1] @ f.T, shape[2][:, None]]).tobytes()
        ).hexdigest()
        and all(
            row[k] == reference[k]
            for k in ("radial_sha", "ion_reference", "basis", "aux")
        )
    ):
        raise ValueError("changed structure or radial reference")
    g = row["ground"]
    old = reference["variants"][0]
    for k in ("gas", "host", "ghost"):
        if g[k]["basis_sha256"] != old["ground"][k]["basis_sha256"]:
            raise ValueError("changed inner AO or fitting basis")
    if not all(
        g["exterior"][k] == old["exterior"][k]
        for k in ("basis", "count", "primitive_sha256", "orbital_Ha")
    ):
        raise ValueError("changed frozen exterior template")
    if not (
        g["d2"] == (key != "mixed" and swap is None)
        and all(
            g[k]["gradient_Ha"] < 1e-10
            and g[k]["fock_error_Ha"] < 1e-8
            and g[k]["energy_error_Ha"] < 1e-8
            for k in ("host", "ghost")
        )
        and g["host"]["dipole_residual"] < 1e-10
        and g["host"]["oxygen_count"] == 160
        and g["exterior"]["defect"] < 1e-10
        and abs(g["exterior"]["electrons"] - 320) < 1e-9
        and row["replay"]["bands_cm1"] < 1e-7
        and row["replay"]["oscillator_strength"] < 1e-10
    ):
        raise ArithmeticError("failed ground-state or optical audit")


def report(gas, db, folder):
    start = perf_counter()
    source = json.loads(json.dumps(ce_strain.identity()))
    panel = json.loads((ce_outer.HERE / "ce_ionpanel.json").read_bytes())
    refs = {
        x["structure"]["geometry"]: x for x in panel["rows"] if x["index"] in (8, 9)
    }
    if any(source["sha256"].get(k) != v for k, v in panel["source"]["sha256"].items()):
        raise ValueError("changed baseline implementation")
    rows = {}
    for key in ce_strain.CASES:
        row = json.loads((folder / f"{key}.json").read_bytes())
        if row.pop("source") != source:
            raise ValueError("changed strain implementation or resources")
        check(row, key, refs[row["structure"]["geometry"]])
        rows[key] = row
    old = {k: v["variants"][0]["bands"] for k, v in refs.items()}
    replay = ce_survey._delta(rows["free"]["bands"], old["film"])
    _, ion = ce_outer.restore(gas)
    if (
        rows["free"]["radial_sha"] != ce_structure.sha(gas / "radial.npz")
        or rows["free"]["ion_reference"] != ion["reference"]
    ):
        raise ValueError("different gas input")
    sites = {k: rows[k] for k in ce_strain.NORMALS}
    pred = {k: row["bands"] for k, row in rows.items()}
    pred.update(
        efg=old["paterek"],
        coherent=average(sites),
        normal_incidence=average(sites, transverse=True),
    )
    # Scoring begins here.
    obs, lab = ce_outer.studies(db, ion)
    areas = ce_weight.report(db)
    if lab["film"]["5d1"]["metadata"]["scan_id"] != areas["scan_id"]:
        raise ValueError("different film acquisition")
    targets = ("film", "paterek")
    scans = {k: lab[k]["5d1"]["metadata"]["scan_id"] for k in targets}
    if len(set(scans.values())) != 2 or any(
        lab[k]["5d2"]["metadata"]["scan_id"] != scans[k] for k in targets
    ):
        raise ValueError("changed scan identity")
    data = {}
    for key, b in pred.items():
        sample = (
            rows[key]["structure"]["geometry"]
            if key in rows
            else ("paterek" if key == "efg" else "film")
        )
        score = ce_precision.score(b["bands_cm1"], obs, lab)[sample]
        if score["observed_cm1"] != old[sample][sample]["observed_cm1"]:
            raise ValueError("changed observations")
        ratio = ce_weight.ratio(b)
        data[key] = dict(
            sample=sample,
            **score,
            bands_cm1=b["bands_cm1"][:2],
            oscillator_strength=b["oscillator_strength"][:2],
            ratio=ratio,
            shift_cm1=np.subtract(
                b["bands_cm1"][:2], old[sample]["bands_cm1"][:2]
            ).tolist(),
            both_within_one_percent=max(map(abs, score["relative"])) <= 0.01,
        )
        if sample == "film":
            data[key]["relative_area_error"] = {
                label: ratio / z["ratio"] - 1
                for label, z in areas["backgrounds"].items()
            }
    gap = {
        k: np.subtract(data["efg"]["bands_cm1"], data[k]["bands_cm1"]).tolist()
        for k in ("free", "coherent", "normal_incidence")
    }
    gap["observed"] = np.subtract(
        data["efg"]["observed_cm1"], data["free"]["observed_cm1"]
    ).tolist()
    # For non-negative site fractions w, the ratio is a convex average of
    # f2_i/f1_i with weights proportional to w_i*f1_i. No unknown site
    # fraction is estimated. This bound is specific to isotropic sticks.
    isotropic = [data[k]["ratio"] for k in ("free", *sites)]
    directional = {
        k: ce_weight.ratio(
            dict(
                bands_cm1=r["bands"]["bands_cm1"],
                oscillator_strength=r["normal_incidence"],
            )
        )
        for k, r in sites.items()
    }
    source["sha256"].update(areas["sha256"])
    for file in (
        __file__,
        ce_outer.ce_efg.__file__,
        ce_outer.ce_efg.FACTS,
        ce_precision.__file__,
    ):
        p = Path(file).resolve()
        source["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(
        source=source,
        rows=rows,
        free_replay=replay,
        scores=data,
        isotropic_site_ratio_range=[min(isotropic), max(isotropic)],
        site_ratios_normal_incidence=directional,
        efg_minus_film_cm1=gap,
        scans=scans,
        film_area={k: v["ratio"] for k, v in areas["backgrounds"].items()},
        spectrum_wall_excluding_gas_s=sum(
            v["wall_excluding_gas_s"] for v in rows.values()
        ),
        scoring_and_replay_s=perf_counter() - start,
    )


if __name__ == "__main__":
    gas, db, folder, out = map(Path, sys.argv[1:])
    ce_structure.dump(out, report(gas, db, folder))
