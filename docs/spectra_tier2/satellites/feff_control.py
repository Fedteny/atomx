"""Auxiliary Cu foil comparison applying the frozen atomx kernel also to FEFF10."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from docs.spectra_tier2.diagnostics import residuals
from scripts import cu_k_satellites as sat
from scripts import cu_k_validation as val

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "exafs/six_temperatures.json"
ARCHIVE_SHA = "35993a551d68f5921bb858d1869ff6a8e95c0a4b4b96b9afba7df67759cef309"
PREDICTION_SHA = "5b68d0f3e649563440d6429475b168039c93fed75d4c11152b192ca3b3765a61"
LOW_SHA = "b3a4d82d480fa602aae909634bc2bfcc8cdc1dd52160e1f169b9e987144f09c8"
FINE_SHA = "fdca795b4d80292ed4c2fe5e312ec5e3b56bf0b34318121333dafb49a86353ea"
T = val.series.T
K = np.arange(181) / 20
sha = val.foil.sha256


def digest(matrix):
    return hashlib.sha256(
        np.ascontiguousarray(matrix, dtype="<f8").tobytes()
    ).hexdigest()


def extract(root):
    """Require the exact archived path identities and native samples including k=0."""
    records = json.loads(ARCHIVE.read_text())["temperatures"]
    traces, raw = [], {}
    for t in map(str, T):
        rows, part_hashes = [], []
        parts = records[t]["feff_parts"]
        for part, start, count in zip(parts, (0, 1200), (1200, 1159), strict=True):
            folder = root / "six_temperatures" / t / "1200" / str(start)
            files = {
                n: sha(folder / n) for n in ("chi.dat", "feff.bin", "list.dat", "log")
            }
            ids = part["first"], part["count"]
            if ids != (start + 1, count) or files != part["sha256"]:
                raise ValueError(f"changed FEFF10 batch {folder}")
            part_hashes.append(files["chi.dat"])
            path = folder / "chi.dat"
            text = path.read_text()
            used = text.split("inp sig2\n")[1].splitlines()[:count]
            if not (
                re.search(rf"\b{count}/\s*{count} paths used", text)
                and re.search(rf"Temp=\s+{t}\.00\s+Debye_temp=\s+343\.00", text)
                and "POT  SCF" in text
                and "S02=1.000" in text
                and [int(r.split()[1]) for r in used]
                == list(range(start + 1, start + count + 1))
            ):
                raise ValueError(f"wrong temperature or coverage {path}")
            x, y = np.loadtxt(path, usecols=(0, 1)).T
            np.testing.assert_array_equal(x[: len(K)], K)
            if not np.isfinite(y).all():
                raise ValueError("nonfinite FEFF10 data")
            rows.append(y[: len(K)])
        traces.append(rows[0] + rows[1])
        raw[t] = part_hashes
    return np.array(traces), raw


def prepare(root):
    fine, raw = extract(root)
    native = fine[:, ::2]
    frozen = val.read("feff", 5)[:, :, 4]
    errors = np.max(abs(native[:, 30:] - frozen), axis=1)
    if not np.all(errors <= 1e-9):
        raise ArithmeticError("FEFF10 overlap failed")
    print("Max errors", errors, "low SHA", digest(native[:, :30]))
    return dict(
        temperatures_K=T.tolist(),
        k_inv_A=K[:60:2].tolist(),
        chi=native[:, :30].tolist(),
        midpoint_chi=fine[:, 1::2].tolist(),
        overlap_max=dict(zip(map(str, T), errors.tolist(), strict=True)),
        raw_chi_sha256=raw,
        native_f64le_sha256=digest(fine),
    )


def spectra(data):
    np.testing.assert_array_equal(data["temperatures_K"], T)
    np.testing.assert_array_equal(data["k_inv_A"], K[:60:2])
    records = json.loads(ARCHIVE.read_text())["temperatures"]
    raw = {
        t: [part["sha256"]["chi.dat"] for part in records[t]["feff_parts"]]
        for t in map(str, T)
    }
    if data["raw_chi_sha256"] != raw or not all(
        0 <= data["overlap_max"][t] <= 1e-9 for t in raw
    ):
        raise ValueError("invalid FEFF10 source or overlap")
    low = np.array(data["chi"])
    if low.shape != (len(T), 30) or digest(low) != LOW_SHA:
        raise ValueError("low-k FEFF10 data changed")
    frozen = val.read("feff", 5)[:, :, 4]
    chi = np.concatenate([low, frozen], axis=1)
    fine = np.empty((len(T), len(K)))
    fine[:, ::2] = chi
    fine[:, 1::2] = data["midpoint_chi"]
    if digest(fine) != FINE_SHA or data["native_f64le_sha256"] != FINE_SHA:
        raise ValueError("native FEFF10 data changed")
    return chi, fine


def run(out, prediction, root):
    if sha(ARCHIVE) != ARCHIVE_SHA or sha(prediction) != PREDICTION_SHA:
        raise ValueError("reference or primary atomx prediction changed")
    source = [
        Path(__file__),
        Path(sat.__file__),
        Path(sat.sat.__file__),
        Path(sat.loss.__file__),
        Path(residuals.__file__),
        sat.loss.POLES,
        ARCHIVE,
        prediction,
        HERE / "threshold.csv",
        HERE / "threshold.json",
        HERE / "midpoints.csv",
        HERE / "midpoints.json",
    ]
    inputs = {p.name: sha(p) for p in source}
    if root is not None:
        data = prepare(root)
    else:
        data = json.loads(Path(__file__).with_suffix(".json").read_text())["feff_input"]
    chi, fine = spectra(data)
    p = sat.kernel()
    feff, weights = sat.apply(chi, p)
    dense, _ = sat.apply(fine, p)
    errors = np.max(abs(feff - dense), axis=1)
    z = np.loadtxt(prediction, delimiter=",", skiprows=1, usecols=(0, 1, 2)).reshape(
        10, 61, 3
    )
    np.testing.assert_array_equal(z[:, :, :2], val.read("atomx", 8)[:, :, :2])
    atomx = z[:, :, 2]
    theory, _ = sat.spectra()
    recomputed, check = sat.apply(theory, p)
    np.testing.assert_array_equal(check, weights)
    np.testing.assert_allclose(recomputed, atomx, atol=1e-12, rtol=0)
    scores = val.evaluate(dict(candidate=feff, atomx=atomx), amplitude_cases=set())
    rows = scores["scores"]
    if len(rows) != 15:
        raise ValueError("missing experimental case")
    wins = {}
    for first, second in (
        ("candidate", "feff"),
        ("atomx", "candidate"),
        ("atomx", "feff"),
    ):
        wins[f"{first}_vs_{second}"] = {
            metric: sum(r[first][metric] < r[second][metric] for r in rows.values())
            for metric in ("R", "high_R")
        }
    if inputs != {p.name: sha(p) for p in source}:
        raise ValueError("changed source during evaluation")
    # Algebraic explanation of the room-temperature gap, atomx minus FEFF10.
    pair = [rows["293"][m] for m in ("atomx", "candidate")]
    terms = {
        window: residuals.decompose(
            np.array([v[prefix + "amplitude"] for v in pair]),
            np.array([v[prefix + "R"] for v in pair]),
        )
        for window, prefix in (("full", ""), ("high", "high_"))
    }
    # The shared evaluator's default gate compares candidate to bare atomx.
    # Record only pairwise counts with explicit model identities here.
    result = dict(
        labels=dict(
            baseline="atomx TF32",
            feff="FEFF10 2359",
            candidate="FEFF10 + atomx kernel",
            atomx="atomx TF32 + atomx kernel",
        ),
        feff_input=data,
        kernel=dict(
            bins=32,
            step_eV=p.step_eV,
            zero=p.probability[0],
            available_min=float(weights.min()),
            available_max=float(weights.max()),
        ),
        feff_refinement_max=dict(zip(map(str, T), errors.tolist(), strict=True)),
        refinement_pass=bool(np.max(errors) < 0.005),
        strict_lower=wins,
        atomx_minus_candidate_293=terms,
        scores=rows,
        sources={**scores["sources"], **inputs},
        inputs=scores["inputs"],
    )
    print(wins, "max refinement", errors.max())
    with out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--prediction", type=Path, default=HERE / "prediction.csv")
    cli.add_argument(
        "--work", type=Path, help="FEFF10 work directory containing six_temperatures"
    )
    args = cli.parse_args()
    run(args.out, args.prediction, args.work)
