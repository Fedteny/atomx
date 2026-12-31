"""Matched K-alpha centroids, fine structure and absolute energy errors."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from docs.nist_spin import breit, qed
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
GATES = ("mae_eV", "max_eV", "split_mae_eV")


def doublet(two, three):
    if not np.isfinite([two, three]).all():
        raise ValueError("nonfinite pair")
    center = (two + 2 * three) / 3
    split = three - two
    return dict(KL2=two, KL3=three, centroid=center, splitting=split)


def join(states, magnetic, pass_breit, key):
    """Match independently computed spinors before combining energy increments."""
    for hole, other in magnetic["states"].items():
        state = states[hole]
        if (
            len(state["spinor_sha256"]) != 64
            or state["spinor_sha256"] != other["spinor_sha256"]
            or breit.check_state(state, other) != 0
        ):
            raise ValueError("inconsistent spinor or baseline")
    qr = qed.line(states, key)
    b = magnetic["lines"][key]
    base = qr["baseline_eV"]
    if base != b["baseline_eV"]:
        raise ValueError("baseline disagreement")
    se = qr["replace_se_eV"]
    wk = qr["wk_eV"]
    values = dict(
        baseline=base,
        WK_only=base + wk,
        Shabaev_only=base + se["shabaev"],
        Welton_WK=base + se["welton"] + wk,
        Shabaev_WK=base + se["shabaev"] + wk,
    )
    if pass_breit:
        values["frequency_recoil"] = b["corrected_eV"]
        for method in ("shabaev", "welton"):
            # Reconstruct independently as differences of complete one-hole sums.
            def total(h, model=method):
                s, t = states[h], magnetic["states"][h]
                v = s["terms_Ha"]
                return (
                    v["DF"]
                    + v["Breit"]
                    + v["VP"]
                    + s["se_Ha"][model]
                    + s["wk_Ha"]
                    + sum(t["delta_Ha"].values())
                )

            rebuilt = (total("K") - total(key[1:])) * HARTREE_EV
            e = b["corrected_eV"] + se[method] + wk
            if not abs(rebuilt - e) < 1e-8:
                raise ValueError("duplicate or omitted contribution")
            values["all_" + method] = e
    return values


def score(pairs):
    a = np.array([[v[k] for k in xes.LINES] for v in pairs.values()])
    c = np.array([v["centroid"] for v in pairs.values()])
    d = np.array([v["splitting"] for v in pairs.values()])
    norm = (a[:, 0] ** 2 + 2 * a[:, 1] ** 2) / 3
    np.testing.assert_allclose(norm, c**2 + 2 * d**2 / 9, rtol=1e-11, atol=1e-12)
    return dict(
        mae_eV=np.abs(a).mean(),
        max_eV=np.abs(a).max(),
        split_mae_eV=np.abs(d).mean(),
        centroid_mae_eV=np.abs(c).mean(),
        centroid_fraction_weighted_mse=float(c @ c / norm.sum())
        if norm.sum()
        else None,
        fixed_centroid_mae_floor_eV=0.75 * np.abs(c).mean(),
        fixed_splitting_mae_floor_eV=0.5 * np.abs(d).mean(),
    )


def report(rad, mag, ref):
    errors = {}
    theoretical = {}
    drifts = {}
    energies = {}
    for name in xes.PANEL:
        obs = ref[name]["lines"]
        if any(obs[k]["blend"] != ("KL2,3" if name == "Ne" else "") for k in xes.LINES):
            raise ValueError("resolved panel changed")
        for ns in ("120", "160"):
            states = rad["cases"][name][ns]
            case = mag["cases"][name][ns]
            predictions = [
                join(states, case, mag["numerical_pass"], k) for k in xes.LINES
            ]
            for k, v in zip(xes.LINES, predictions, strict=True):
                v["NIST"] = obs[k]["theory_eV"]
            for model in predictions[0]:
                pair = [v[model] for v in predictions]
                if ns == "120":
                    energies.setdefault(model, {})[name] = doublet(*pair)
                    if model != "NIST":
                        theoretical.setdefault(model, {})[name] = doublet(
                            *(
                                p - obs[k]["theory_eV"]
                                for k, p in zip(xes.LINES, pair, strict=True)
                            )
                        )
                    if name != "Ne":
                        errors.setdefault(model, {})[name] = doublet(
                            *(
                                p - obs[k]["direct_eV"]
                                for k, p in zip(xes.LINES, pair, strict=True)
                            )
                        )
                else:
                    drift = doublet(
                        *(
                            p - energies[model][name][k]
                            for k, p in zip(xes.LINES, pair, strict=True)
                        )
                    )
                    drifts[model] = max(
                        drifts.get(model, 0.0), *map(abs, drift.values())
                    )
    metrics = {m: score(rows) for m, rows in errors.items()}
    for m, v in metrics.items():
        v["lower_than_nist_lines"] = sum(
            int(abs(row[k]) < abs(errors["NIST"][name][k]))
            for name, row in errors[m].items()
            for k in xes.LINES
        )
        v["max_grid_change_eV"] = drifts[m]
        for target in ("baseline", "NIST"):
            v["beats_" + target] = bool(
                drifts[m] < 1e-3 and all(v[k] < metrics[target][k] for k in GATES)
            )
    return dict(
        magnetic_numerical_pass=mag["numerical_pass"],
        energies_eV=energies,
        direct_error_eV=errors,
        vs_direct=metrics,
        theory_difference_eV=theoretical,
        vs_theory={m: score(v) for m, v in theoretical.items()},
    )


def run():
    rad = qed.replay(json.loads((HERE / "qed.json").read_bytes()))
    mag = breit.run(replay=json.loads((HERE / "breit.json").read_bytes()))
    data = report(rad, mag, json.loads((xes.HERE / "nist.json").read_bytes()))
    paths = [
        Path(__file__).resolve(),
        HERE / "qed.json",
        HERE / "breit.json",
        xes.HERE / "nist.json",
    ]
    data["sources"] = {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths}
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["vs_direct"], indent=2))
