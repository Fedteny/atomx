"""Verify linked checkpoints before comparing the distinct Ce observables."""

import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import ce_ionpanel, ce_outer, ce_structure, ce_twin

HERE = ce_outer.HERE


def verify():
    paths = {}

    def pin(path, expected=None):
        key = str(path.resolve().relative_to(ce_outer.ROOT))
        digest = ce_structure.sha(path)
        if (
            expected is not None
            and expected != digest
            or paths.setdefault(key, digest) != digest
        ):
            raise ValueError(f"source mismatch {key}")

    for name in (__file__, HERE / "ce_lowdin_plot.py"):
        pin(Path(name))

    def load(key):
        file = HERE / f"ce_{key}.json"
        pin(file)
        r = json.loads(file.read_bytes())
        if key == "displaced_tail_failed":
            # An earlier optimizer failed. Record the immutable historical
            # digest with that attempt only, never as the current code.
            return r
        if key in ("weight", "anharmonic"):
            s = r
        else:
            s = r["source"]
            if s["baseline"] != ce_ionpanel.BASE:
                raise ValueError(f"unmatched baseline {key}")
        for f, h in s["sha256"].items():
            pin(ce_outer.ROOT / f, h)
        return r

    data = load("ionpanel")
    samples = data["samples"]
    control = json.loads((HERE / "ce_outer_exact.json").read_bytes())
    if [
        ce_ionpanel.compare(r, control) for r in data["rows"] if r["index"] >= 6
    ] != samples:
        raise ValueError("changed independent-oxygen control")
    rows = {r["index"]: r for r in data["rows"]}
    clock = load("twin")
    early = load("twin_load")
    if (
        early["source"] != clock["source"]
        or early["load_ok"]
        or not all(early[k] == v for k, v in ce_twin.ratios(early["runs"]).items())
    ):
        raise ArithmeticError("unmatched load control")
    if not all(clock[k] == v for k, v in ce_twin.ratios(clock["runs"]).items()):
        raise ArithmeticError("changed crossover")
    sample = rows[1]["variants"][0]
    for run in [*clock["runs"], *early["runs"]]:
        if not (
            run["exterior"]["operator_sha256"] == sample["exterior"]["operator_sha256"]
            and run["ion"]["reference"] == rows[1]["ion_reference"]
        ):
            raise ArithmeticError("unmatched fresh states")
        for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            if not np.max(abs(np.subtract(run["bands"][k], sample["bands"][k]))) < tol:
                raise ArithmeticError("fresh spectrum mismatch")
    grid = {}
    for i in (8, 9):
        r = rows[i]
        d = load(f"cross{i}")
        geo = r["structure"]["geometry"]
        if any(r[k] != d[k] for k in ("structure", "site_sha256", "aux", "radial_sha")):
            raise ValueError("changed sample or radial frame")
        variants = [r["variants"][0], *d["variants"]]
        obs = np.array(variants[0]["bands"][geo]["observed_cm1"])
        pred = np.array([v["bands"]["bands_cm1"][:2] for v in variants])
        grid[geo] = dict(
            observed_cm1=obs.tolist(),
            bands_cm1=pred.tolist(),
            span_cm1=np.ptp(pred, axis=0).tolist(),
            inside_one_percent=np.all(abs(pred / obs - 1) <= 0.01, axis=1).tolist(),
            mixed_difference_cm1=(pred[3] - pred[2] - pred[1] + pred[0]).tolist(),
        )
    offset = {
        k: np.subtract(grid["paterek"][k], grid["film"][k]).tolist()
        for k in ("observed_cm1", "bands_cm1")
    }
    weight = load("weight")
    charge, projected = [load(k) for k in ("intermediate", "intermediate_pair")]
    if (
        not charge["frame_sha"] == projected["frame_sha"]
        or charge["frame"] != projected["frame"]
    ):
        raise ValueError("changed mode or orbital data")
    vertex = {}
    for r in (charge, projected):
        x = r["bands"]
        vertex[r["source"]["source_leg"]] = dict(
            change_cm1=np.subtract(
                x["constrained"]["bands_cm1"][:2], x["control"]["bands_cm1"][:2]
            ).tolist(),
            max_residual_Ha=max(max(v["residual_Ha"]) for v in r["roots"].values()),
        )
    vib, bath, tail, failed = [
        load(k)
        for k in (
            "displaced",
            "displaced_bath",
            "displaced_tail",
            "displaced_tail_failed",
        )
    ]
    if not (
        len(bath["results"]) == 10
        and len(tail["results"]) == len(failed["results"]) == 4
        and all("failure" in q for q in failed["results"])
    ):
        raise ValueError("missed a failed or displaced case")
    norms = np.max(
        np.abs([z["comparison"]["scf_minus_quadratic_eV"] for z in tail["results"]]),
        axis=0,
    )
    local = {}
    for name in ("anharmonic", "wide"):
        model = load(name)
        if [r["index"] for r in model["controls"]] != [0, 1, 2, 3]:
            raise ArithmeticError("lost a displacement control")
        local[name] = dict(
            first_eV=[r["sticks"]["energy_eV"][0] for r in model["results"]],
            tail_error_eV=[r["scf_minus_local_eV"][3] for r in model["controls"]],
            globally_single_well=[r["globally_single_well"] for r in model["results"]],
            converged=[r["local_converged"] for r in model["results"]],
        )
    return dict(
        sha256=paths,
        local=local,
        per_sample={s["name"]: s["within_one_percent"] for s in samples},
        augmentation=grid,
        efg_minus_film=offset,
        film_ratio=weight["backgrounds"]["chord"]["ratio"],
        f_ratio=weight["prediction"]["joint"],
        intermediate=vertex,
        quadratic_max_error_eV=norms.tolist(),
        step_stable=[x["physical"]["step_converged"] for x in vib["results"]],
        load_ok=clock["load_ok"],
        timing=clock["ratio"],
        tenfold=clock["tenfold"],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[1], verify())
