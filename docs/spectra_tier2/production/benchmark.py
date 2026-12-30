"""Time one Cu kernel version in a fresh process. Compare both to frozen observations."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from atomx.scattering import closed_paths, debye, real_space
from scripts import cu_k_bending as bend
from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report
from scripts import tier2_cu_shells as shells

DOC = Path(__file__).resolve().parents[1]


def run(archive, work, arm, measure_batch):
    old = json.loads((DOC / "diagnostics/combined.json").read_text())["hashes"]
    frozen = DOC / "exafs/six_temperatures.csv"
    names = DOC / "exafs/six_temperatures.json"
    prediction = DOC / "bending/prediction.csv"
    sources = [
        Path(m.__file__)
        for m in [real_space, closed_paths, debye, shells, report, series, foil, bend]
    ]
    files = [
        *sources,
        Path(__file__),
        archive,
        work / "six.npz",
        frozen,
        names,
        prediction,
    ]
    hashes = {f.name: foil.sha256(f) for f in files}
    for f in (archive, work / "six.npz", frozen, names):
        if hashes[f.name] != old[f.name]:
            raise ValueError(f"wrong reference {f.name}")
    for f in sources[:3]:
        if (hashes[f.name] == old[f.name]) != (arm == "A"):
            raise ValueError(f"wrong version {f.name}")
    ref = np.loadtxt(frozen, delimiter=",", skiprows=1).reshape(len(series.T), -1, 5)
    bent = np.loadtxt(prediction, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(bent[:, :3], ref.reshape(-1, 5)[:, :3])
    score_ref = json.loads(names.read_text())["temperatures"]["293"]["atomx"]
    with np.load(work / "six.npz") as data:
        orders = {k: data[k] for k in ("exact", "leg", "count", "classes")}
    with np.load(archive) as data:
        np.testing.assert_array_equal(foil.GRID, data["ip16_32_k"])
        model = {k: data[k] for k in data.files if k.startswith("ip16_32_")}
    target = series.targets(foil.ARCHIVE)[-1]
    xyz, p, d, kappa = shells.electronic_inputs(model, 8, 12)
    args = bend.source(archive)
    np.testing.assert_array_equal(args[0], p)
    np.testing.assert_array_equal(args[2], kappa)
    np.testing.assert_array_equal(args[1], d[:, [0, 1, -1]])
    shells.propagate((xyz, p[:1], d[:1], kappa[:1]), 293)
    load = [os.getloadavg()[0]]
    cpu = time.process_time()
    start = time.perf_counter()
    result = shells.compute(model, 8, 12, 293, max_legs=6)
    scores = report.scores(result["chi"], target)
    elapsed = time.perf_counter() - start
    cpu1 = time.process_time() - cpu
    info = dict(
        arm=arm,
        seconds=elapsed,
        scores=scores,
        hashes=hashes,
        affinity=sorted(os.sched_getaffinity(0)),
    )
    if arm == "B":
        augmented = result["chi"] + bend.correction(293, *args)
        new = report.scores(augmented, target)
        total = time.perf_counter() - start
        info.update(augmented_s=total, bending_s=total - elapsed, augmented_scores=new)
    else:
        total = elapsed
    cpu2 = time.process_time() - cpu
    load.append(os.getloadavg()[0])
    errors = {k: float(np.max(abs(result[k] - orders[k]))) for k in ("exact", "leg")}
    for k in ("count", "classes"):
        np.testing.assert_array_equal(result[k], orders[k])
    errors.update(
        chi=float(np.max(abs(result["chi"] - ref[-1, :, 2]))),
        scores=max(abs(scores[k] - score_ref[k]) for k in score_ref),
        residual=float(max(result["residual"])),
    )
    if arm == "B":
        errors["augmented"] = float(np.max(abs(augmented - bent[-len(p) :, 4])))
    if not all(x <= 1e-9 for x in errors.values()):
        raise ArithmeticError(errors)
    ratios = [cpu1 / elapsed, cpu2 / total]
    info.update(
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_ratio=ratios,
        load=load,
        guard=min(ratios) >= 0.85 and max(load) <= 8,
        errors=errors,
    )
    if measure_batch:
        start = time.perf_counter()
        results = closed_paths.closed_paths_temperatures(
            xyz, p, d, kappa, temperatures_K=series.T, half_length_A=8, max_legs=6
        )
        elapsed = time.perf_counter() - start
        delta = np.stack([r["exact"].sum(0) for r in results]) - ref[:, :, 3]
        np.testing.assert_allclose(delta, 0, atol=1e-9, rtol=0)
        info.update(
            ten_temperature_paths_s=elapsed, matched_delta=float(np.max(abs(delta)))
        )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("arm", choices=["A", "B"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", action="store_true")
    opts = parser.parse_args()
    data = run(opts.archive, opts.work, opts.arm, opts.batch)
    opts.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(
        data["arm"],
        data["seconds"],
        data.get("augmented_s"),
        data["guard"],
        data["errors"],
    )
