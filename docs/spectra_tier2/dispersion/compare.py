"""Predeclared two-window Cu experiment and checks against the direct references."""

import argparse
import json
from pathlib import Path

import numpy as np

from docs.spectra_tier2.diagnostics import residuals
from scripts import cu_k_temperature as series
from scripts import tier2_cu_predict as cu
from scripts import tier2_cu_report as report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
K = cu.GRID
sha = cu.foil.sha256


def load_table(path, cols, temps):
    raw = np.loadtxt(path, delimiter=",", skiprows=1).reshape(len(temps), len(K), cols)
    if not np.isfinite(raw).all():
        raise ValueError(path)
    np.testing.assert_array_equal(
        raw[:, :, 0], np.broadcast_to(temps[:, None], raw.shape[:2])
    )
    np.testing.assert_array_equal(raw[:, :, 1], np.broadcast_to(K, raw.shape[:2]))
    return raw


def curves():
    files = [
        ROOT / "exafs/six_temperatures.csv",
        ROOT / "reciprocal/ten.csv",
        HERE / "tf32.csv",
        HERE / "tf64.csv",
    ]
    ref = json.loads((ROOT / "production/verification.json").read_text())
    check = json.loads((ROOT / "reciprocal/ten.json").read_text())
    if (
        sha(files[0]) != ref["hashes"][files[0].name]
        or sha(files[1]) != check["hashes"][files[1].name]
    ):
        raise ValueError("direct or reciprocal reference changed")
    for path in files[2:]:
        if sha(path) != json.loads(path.with_suffix(".json").read_text())["csv_sha256"]:
            raise ValueError(path)
    raw = load_table(files[0], 5, series.T)
    old = load_table(files[1], 7, series.T)
    new = load_table(files[2], 8, series.T)
    dense = load_table(files[3], 8, series.T[[0, -1]])
    np.testing.assert_allclose(old[:, :, 4], raw[:, :, 2], atol=1e-9, rtol=0)
    for a in (new, dense):
        np.testing.assert_array_equal(a[:, :, 4] + a[:, :, 5], a[:, :, 6])
        if a[:, :, 7].max() > 1e-9:
            raise ArithmeticError("linear residual")
    models = dict(
        high_frequency=old[:, :, 4],
        previous=old[:, :, 5],
        thomas_fermi=new[:, :, 4],
        atomx=new[:, :, 6],
        feff=raw[:, :, 4],
    )
    return models, new, dense, files


def evaluate():
    models, new, dense, files = curves()
    y = series.targets(cu.foil.ARCHIVE)
    pairs = series.T[[0, -1]]
    rows = {
        str(t): report.compare({m: v[i] for m, v in models.items()}, y[i])
        for i, t in enumerate(series.T)
    }
    rows["cooling"] = report.compare(
        {m: v[0] - v[-1] for m, v in models.items()}, y[0] - y[-1]
    )
    rows.update(report.aps_check({m: v[-1] for m, v in models.items()}))
    old = json.loads((ROOT / "production/verification.json").read_text())
    for key, row in rows.items():
        reference = (
            old["temperatures"][key]
            if key.isdigit()
            else (old[key] if key == "cooling" else old["aps"][key])
        )
        for a, b in (
            ("feff", "feff"),
            ("previous", "bent"),
            ("high_frequency", "atomx"),
        ):
            for metric, x in reference[b].items():
                np.testing.assert_allclose(row[a][metric], x, atol=1e-9, rtol=0)
    gates = {}
    for key in ("11", "293", "derivative", "cooling"):
        cur, prev = rows[key]["atomx"], rows[key]["previous"]
        gates[key] = dict(
            full=cur["R"] <= prev["R"], high=cur["high_R"] < prev["high_R"]
        )
        if key != "cooling":
            gates[key]["amplitude"] = abs(cur["high_amplitude"] - 1) < abs(
                prev["high_amplitude"] - 1
            )
    delta = np.max(abs(new[[0, -1], :, 6] - dense[:, :, 6]), axis=1)
    dense_scores = {
        str(t): report.scores(z[:, 6], target)
        for t, z, target in zip(pairs, dense, y[[0, -1]], strict=True)
    }
    terms = {}
    for key, row in rows.items():
        terms[key] = {}
        for baseline in ("previous", "feff"):
            norm, r = np.array(
                [
                    [row[name][metric] for name in ("atomx", baseline)]
                    for metric in ("high_amplitude", "high_R")
                ]
            )
            terms[key][baseline] = residuals.decompose(norm, r)
    sources = files + [
        Path(__file__),
        Path(residuals.__file__),
        cu.TF_COMPACT,
        *(Path(m.__file__) for m in (series, report, report.aps, cu.foil)),
    ]
    return dict(
        order=list(models),
        scores=rows,
        high_k_decomposition=terms,
        criteria=gates,
        bins_delta_chi=delta.tolist(),
        endpoint_64=dense_scores,
        accepted=all(all(x.values()) for x in gates.values())
        and bool(np.max(delta) < 0.005),
        inputs={p.name: sha(p) for p in sources},
        experiment=series.DIGESTS,
        aps_inputs={
            k: report.aps.SHA256[k] for k in (report.aps.XDI, report.aps.REDUCER)
        },
    )


def verify_prediction(path):
    _, new, _, _ = curves()
    with np.load(path) as f:
        meta = json.loads(f["metadata"].item())
        if (
            meta["model"] != "ip16_32_tf"
            or meta["dispersion"] != "thomas_fermi"
            or meta["archive_sha256"] != sha(cu.TF_COMPACT)
            or not meta["bending"]
            or meta["engine"] != "reciprocal"
        ):
            raise ValueError("wrong prediction")
        np.testing.assert_array_equal(f["temperatures_K"], series.T)
        np.testing.assert_array_equal(f["k"], K)
        np.testing.assert_array_equal(f["count"], cu.COUNT)
        np.testing.assert_array_equal(f["classes"], cu.CLASSES)
        diffs = {}
        for col, key in enumerate(
            ("single", "full", "chi", "delta_chi", "combined", "residual"), 2
        ):
            np.testing.assert_allclose(f[key], new[:, :, col], rtol=0, atol=1e-9)
            diffs[key] = float(np.max(abs(f[key] - new[:, :, col])))
    return dict(sha256=sha(path), metadata=meta, max_abs=diffs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--forward", type=Path)
    args = p.parse_args()
    data = evaluate()
    if args.forward:
        data["live"] = verify_prediction(args.forward)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["criteria"], data["bins_delta_chi"], data["accepted"])
    for key, row in data["scores"].items():
        print(
            key,
            *[
                tuple(round(row[m][k], 6) for k in ("R", "high_R"))
                for m in data["order"]
            ],
        )
    if not data["accepted"]:
        raise SystemExit(1)
