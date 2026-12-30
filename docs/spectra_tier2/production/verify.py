"""Cross-check a fresh transfer with the old solver, the final path kernel and the foil."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report
from scripts import tier2_cu_shells as shells
from scripts import tier2_cu_six_temperatures as six
from scripts import tier2_cu_transfer as transfer_driver
from scripts import tier2_feff_batches as batches

ROOT = Path(__file__).resolve().parents[1]


def verify(work, archive, actual):
    ref = ROOT / "exafs"
    frozen = ref / "six_temperatures.csv"
    bent = ROOT / "bending/prediction.csv"
    transfer = json.loads((actual / "six_temperatures.json").read_text())
    previous = json.loads((ref / "six_temperatures.json").read_text())
    if transfer["source"] != previous["source"] or transfer["source"] != foil.sha256(
        archive
    ):
        raise ValueError("wrong electronic archive")
    files = [
        archive,
        frozen,
        bent,
        actual / "six_temperatures.json",
        actual / "batches.json",
        Path(__file__),
    ]
    files.extend(
        Path(m.__file__)
        for m in [
            shells,
            shells.real_space,
            shells.closed_paths,
            shells.debye,
            report,
            six,
            transfer_driver,
            batches,
            series,
            foil,
        ]
    )
    now = {p.name: foil.sha256(p) for p in files}
    for name, key in [
        ("real_space.py", "real_space"),
        ("closed_paths.py", "paths"),
        ("debye.py", "debye"),
        ("tier2_cu_shells.py", "shells"),
        ("tier2_cu_six_temperatures.py", "code"),
    ]:
        if transfer[key] != now[name]:
            raise ValueError("different resolvent driver")
    y = series.targets(foil.ARCHIVE)

    def table(file, n):
        raw = np.loadtxt(file, skiprows=1, delimiter=",").reshape(
            len(series.T), len(foil.GRID), n
        )
        np.testing.assert_array_equal(
            raw[:, :, 0], np.broadcast_to(series.T[:, None], y.shape)
        )
        np.testing.assert_array_equal(raw[:, :, 1], np.broadcast_to(foil.GRID, y.shape))
        return raw

    base = table(frozen, 5)
    replay = table(actual / frozen.name, 5)
    prediction = table(bent, 21)
    np.testing.assert_array_equal(replay[:, :, 4], base[:, :, 4])
    np.testing.assert_array_equal(prediction[:, :, 2], base[:, :, 2])
    with np.load(archive) as f:
        args = shells.electronic_inputs(f, 8, 12)
    rows = shells.closed_paths.closed_paths_temperatures(
        *args, half_length_A=8, temperatures_K=series.T, max_legs=6
    )
    delta = prediction[:, :, 4] - prediction[:, :, 2]
    data = dict(
        hashes=now,
        replay_path_source=transfer["paths"],
        experimental_sha256=series.DIGESTS,
        temperatures={},
        deltas={},
        counts=rows[0]["count"].tolist(),
    )

    def check(name, a, b):
        size = float(np.max(abs(a - b)))
        if not size <= 1.0e-9:
            raise ArithmeticError(name, size)
        data["deltas"][name] = max(data["deltas"].get(name, 0.0), size)

    curves = []
    for i, (temp, item) in enumerate(zip(series.T, rows, strict=True)):
        case = transfer["temperatures"][str(temp)]
        trace = work / ("cu8.npz" if temp == 293 else f"temperatures/t{temp}.npz")
        if (
            case["leg_source"] != foil.sha256(trace)
            or sum(x["count"] for x in case["feff_parts"]) != 2359
        ):
            raise ValueError("wrong full propagator or FEFF path count")
        with np.load(trace) as z:
            if (
                z["real_space"] != now["real_space.py"]
                or z["paths"] != transfer["paths"]
                or z["source"] != transfer["source"]
                or z["debye"] != transfer["debye"]
                or z["code"] != transfer["shells"]
            ):
                raise ValueError("mismatched cached input")
            np.testing.assert_array_equal(z["xyz"], args[0])
            for key in ["exact", "leg", "count", "classes"]:
                np.testing.assert_array_equal(item[key][:3], z[key])
            chi = z["full"] + (item["exact"] - item["leg"]).sum(0)
            check("residual", z["residual"], 0)
        np.testing.assert_array_equal(item["count"], [176, 5310, 41910, 108960, 42240])
        exact = item["exact"].sum(0)
        np.testing.assert_array_equal(chi, replay[i, :, 2])
        np.testing.assert_array_equal(exact, replay[i, :, 3])
        check("base", chi, base[i, :, 2])
        check("matched", exact, base[i, :, 3])
        check("bent", chi + delta[i], prediction[i, :, 4])
        models = dict(
            atomx=chi, matched=exact, feff=replay[i, :, 4], bent=chi + delta[i]
        )
        curves.append(models)
        scores = report.compare(models, y[i])
        for model in ["atomx", "feff", "matched"]:
            for key, value in scores[model].items():
                check("scores", value, previous["temperatures"][str(temp)][model][key])
        data["temperatures"][str(temp)] = scores
    diff = {key: curves[0][key] - curves[-1][key] for key in curves[0]}
    data["cooling"] = report.compare(diff, y[0] - y[-1])
    data["aps"] = report.aps_check(curves[-1])
    control = json.loads((ref / "batches.json").read_text())["aps"]
    for row, old in [(data["cooling"], previous["cooling"])] + [
        (v, control[k]) for k, v in data["aps"].items()
    ]:
        for model in ["atomx", "matched", "feff"]:
            for k, v in row[model].items():
                check("cooling_or_APS", v, old[model][k])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["work", "archive", "output"]:
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--scores", type=Path, help="folder with six_temperatures.csv and batches.json"
    )
    args = parser.parse_args()
    summary = verify(args.work, args.archive, args.scores or args.work / "out")
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(summary["deltas"])
