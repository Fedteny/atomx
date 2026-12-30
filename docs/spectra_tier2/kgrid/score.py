"""Rescore the accelerated ten-temperature and 10 K predictions without tuning."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_heldout as held
from scripts import cu_k_satellite_predict as live
from scripts import cu_k_satellites as model
from scripts import cu_k_validation as val


def read(path, temps, base):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        if (
            meta["sources"] != live.sources()
            or meta["workers"] != 4
            or not meta["refine"]
        ):
            raise ValueError("need the four-worker refined prediction")
        np.testing.assert_array_equal(z["k_input"], np.arange(91) / 10)
        np.testing.assert_array_equal(z["k"], model.K)
        np.testing.assert_array_equal(z["temperatures_K"], temps)
        if (
            z["residual"].shape != base.shape
            or not np.isfinite(z["residual"]).all()
            or z["residual"].min() < 0
            or z["residual"].max() >= 1e-13
        ):
            raise ArithmeticError("failed refinement")
        chi, available = model.apply(base, model.kernel())
        errors = {}
        for key, ref in [("chi_input", base), ("chi", chi), ("available", available)]:
            np.testing.assert_allclose(z[key], ref, atol=1e-9, rtol=0)
            errors[key] = float(abs(z[key] - ref).max())
        return z["chi"], errors


def compare(ten, extra):
    frozen = json.loads((model.D / "report.json").read_text())
    control = json.loads((model.D / "feff_control.json").read_text())
    external = json.loads((held.HERE / "report.json").read_text())
    base, _ = model.spectra()
    chi, old_errors = read(ten, val.series.T, base)
    res = val.evaluate(dict(candidate=chi), amplitude_cases=())
    scores = {case: row["candidate"] for case, row in res["scores"].items()}
    reference = {case: row["candidate"] for case, row in frozen["scores"].items()}
    feff = {case: row["candidate"] for case, row in control["scores"].items()}
    targets, curves = held.inputs()
    archive = json.loads((held.HERE / "frozen.json").read_text())
    cold, cold_errors = read(
        extra, [10, 11], np.stack([archive["chi_10K"]["atomx"], base[0]])
    )
    np.testing.assert_allclose(cold[0], curves["atomx_kernel"], rtol=0, atol=1e-9)
    for key, target in targets.items():
        name = "nsls91_" + key
        scores[name] = val.score(cold[0], target)
        reference[name] = external["cases"][key]["scores"]["atomx_kernel"]
        feff[name] = external["cases"][key]["scores"]["feff_kernel"]
    if not (scores.keys() == reference.keys() == feff.keys() and len(scores) == 17):
        raise ValueError("unexpected experimental cases")
    errors = {}
    for field in (
        "R",
        "high_R",
        "pearson_r",
        "high_pearson_r",
        "amplitude",
        "high_amplitude",
    ):
        delta = np.max(
            [abs(row[field] - reference[key][field]) for key, row in scores.items()]
        )
        if not np.isfinite(delta) or delta > 1e-9:
            raise ArithmeticError(f"changed {field}")
        errors[field] = float(delta)
    wins = {}
    for field in ("R", "high_R"):
        actual = {key for key, row in scores.items() if row[field] < feff[key][field]}
        expected = {
            key for key, row in reference.items() if row[field] < feff[key][field]
        }
        if actual != expected:
            raise ArithmeticError(f"changed cases for {field}")
        wins[field] = len(actual)
    if wins != {"R": 8, "high_R": 17}:
        raise ArithmeticError("changed common-kernel comparison")
    files = [
        Path(__file__),
        Path(held.__file__),
        model.D / "report.json",
        model.D / "feff_control.json",
        held.HERE / "report.json",
        held.HERE / "frozen.json",
    ]
    return dict(
        sources=live.sources(),
        scoring=res["sources"],
        inputs=res["inputs"],
        references={
            str(f.relative_to(model.D.parents[2])): model.sha(f) for f in files
        },
        ten_max_abs=old_errors,
        cold_max_abs=cold_errors,
        max_metric_change=errors,
        lower_R_vs_common_kernel=wins,
        scores=scores,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["ten", "extra", "out"]:
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    result = compare(args.ten, args.extra)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["max_metric_change"], result["lower_R_vs_common_kernel"])
