"""Join separate Ce experiments at the level of validation, never of states."""

from __future__ import annotations

import json
import sys

import numpy as np

from docs.branch_physics import ce_outer, ce_outer_clock, ce_speed, ce_structure

INPUTS = (
    "outer",
    "outer_exact",
    "outer_clock",
    "permutation",
    "ct_states",
    "ct_mix",
    "ct_vib",
    "ct_quad",
    "ct_transport",
)


def record(digests, path, expected=None):
    key = str(path.relative_to(ce_outer.ROOT))
    if key not in digests:
        digests[key] = ce_structure.sha(path)
    if expected is not None and digests[key] != expected:
        raise ValueError(f"stale input {key}")


def score(variant, key):
    data = variant["bands"]
    y = np.asarray(data["bands_cm1"][:2])
    obs = np.asarray(data[key]["observed_cm1"])
    err = y / obs - 1
    if not np.allclose(err, data[key]["relative"], rtol=0, atol=1e-13):
        raise ValueError("inconsistent relative error")
    return dict(
        predicted_cm1=y.tolist(),
        relative=err.tolist(),
        within_one_percent=bool(max(abs(err)) <= 0.01),
    )


def samples(outer, exact):
    rows = outer["rows"]
    for i, case in zip(range(6, 13), exact["cases"][1:], strict=True):
        row = rows[i]
        name = row["structure"]["geometry"]
        key = name if i < 10 else "series"
        origin = row["variants"][0]
        (current,) = case["rows"]
        if not (
            name == case["geometry"]
            and case["index"] == i
            and current["control"] == 0
            and current["ground"]["host"]["basis_sha256"]
            == origin["ground"]["host"]["basis_sha256"]
            and all(
                current["outer"][k] == origin["outer"][k]
                for k in (
                    "count",
                    "basis",
                    "primitive_sha256",
                    "orbital_Ha",
                    "nuclear_Ha",
                )
            )
            and current["bands"][key]["observed_cm1"]
            == origin["bands"][key]["observed_cm1"]
            and current["replay"]["bands_cm1"] < 1e-7
            and current["replay"]["oscillator_strength"] < 1e-10
        ):
            raise ValueError("unpaired exchange controls")
        yield dict(
            name=name,
            reference=key,
            observed_cm1=origin["bands"][key]["observed_cm1"],
            spectral=score(origin, key),
            four_center=score(current, key),
        )


def edge(transport):
    threshold = transport["onset_eV"]
    for v in transport["results"]:
        data = v["quadratic"]["sticks"]
        e = np.asarray(data["energy_eV"])
        f = np.asarray(data["oscillator_strength"])
        mask = e < threshold
        if not (
            np.all(f >= 0)
            and np.all(np.diff(e) >= 0)
            and abs(f.sum() - data["sum_f"]) < 1e-10
        ):
            raise ValueError("invalid stick spectrum")
        yield dict(
            constrained=v["constrained"],
            first_eV=float(e[0]),
            first_f=float(f[0]),
            sticks_below_reported_onset=int(mask.sum()),
            weight_below=float(f[mask].sum()),
            strongest_in_lower_sector_eV=float(
                e[
                    np.argmax(
                        np.where(np.array(data["lower_electronic_weight"]) > 0.5, f, -1)
                    )
                ]
            ),
        )


def run():
    digests = {}
    root = ce_outer.HERE
    data = {}
    for name in (*INPUTS, "outer_plot", "outer_checks", "batch", "compensation"):
        p = root / f"ce_{name}.py"
        record(digests, p)
        if name not in INPUTS:
            continue
        record(digests, p.with_suffix(".json"))
        r = json.loads(p.with_suffix(".json").read_bytes())
        data[name] = r
        for key, digest in r.get("source", r)["sha256"].items():
            record(digests, ce_outer.ROOT / key, digest)
    clock = data["outer_clock"]
    for suffix in ("load", "repeat"):
        archive = root / f"ce_outer_clock_{suffix}.json"
        record(digests, archive)
        load_control = json.loads(archive.read_bytes())
        if load_control["source"] != clock["source"] or load_control["load_ok"]:
            raise ValueError("unmatched load control")
        for k, v in ce_outer_clock.ratios(load_control["runs"]).items():
            if v != load_control[k]:
                raise ArithmeticError("invalid load control")
        for a, b in zip(clock["runs"], load_control["runs"], strict=True):
            ce_speed.check_ion(a["ion"], b["ion"])
            for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
                if not np.allclose(a["bands"][k], b["bands"][k], rtol=0, atol=tol):
                    raise ArithmeticError("spectrum changed across load checks")
    for k, v in ce_outer_clock.ratios(clock["runs"]).items():
        if v != clock[k]:
            raise ArithmeticError("clock mismatch")
    loads = [x for r in clock["runs"] for x in r["load"] + r["ion"]["timing"]["load"]]
    load_ok = clock["load_ok"] and all(0 <= x < 16 for x in loads)
    results = list(samples(data["outer"], data["outer_exact"]))
    return dict(
        sha256=digests,
        samples=results,
        all_geometries_within_one_percent=all(
            r["four_center"]["within_one_percent"] for r in results
        ),
        powder_references=1,
        local_vibronic=list(edge(data["ct_transport"])),
        load_ok=load_ok,
        load_range=[min(loads), max(loads)],
        tenfold=load_ok and clock["tenfold"],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[1], run())
