"""Check all ten predictions and foil, cooling, APS scores against the direct solve."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import cu_k_temperature as series
from scripts import tier2_cu_predict as cu
from scripts import tier2_cu_report as report

HOME = Path(__file__).resolve().parent


def verify(archive, output):
    ref = HOME.parent / "production/verification.json"
    old = json.loads(ref.read_text())
    baseline = HOME.parent / "exafs/six_temperatures.csv"
    bent = HOME.parent / "bending/prediction.csv"
    sha = cu.foil.sha256
    for p in [baseline, bent]:
        if sha(p) != old["hashes"][p.name]:
            raise ValueError("reference input changed")
    base = np.loadtxt(baseline, delimiter=",", skiprows=1).reshape(10, 61, 5)
    trial = np.loadtxt(bent, delimiter=",", skiprows=1).reshape(10, 61, 21)
    np.testing.assert_array_equal(base[:, :, :3], trial[:, :, :3])
    np.testing.assert_array_equal(
        base[:, :, 0], np.broadcast_to(series.T[:, None], (10, 61))
    )
    np.testing.assert_array_equal(base[:, :, 1], np.broadcast_to(cu.GRID, (10, 61)))
    target = series.targets(cu.foil.ARCHIVE)
    sources = {
        Path(m.__file__).name: sha(Path(m.__file__))
        for m in (
            cu,
            cu.bend,
            cu.reciprocal,
            cu.real_space,
            cu.closed_paths,
            cu.debye,
            cu.foil,
            cu.shells,
        )
    }
    deltas = {}

    def check(name, x, y):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
        deltas[name] = max(deltas.get(name, 0.0), float(np.max(abs(np.asarray(x) - y))))

    with np.load(archive) as f:
        meta = json.loads(f["metadata"].item())
        if (
            meta["source_sha256"] != sources
            or meta["engine"] != "reciprocal"
            or not meta["bending"]
            or meta["archive_sha256"] != sha(cu.COMPACT)
        ):
            raise ValueError("wrong source or electronic archive")
        for k, y in [
            ("temperatures_K", series.T),
            ("k", cu.GRID),
            ("count", cu.COUNT),
            ("classes", cu.CLASSES),
            ("channels", np.full(10, 1929)),
        ]:
            np.testing.assert_array_equal(f[k], y)
        np.testing.assert_array_equal(f["chi"] + f["delta_chi"], f["combined"])
        check("residual", f["residual"], 0)
        check("single", f["single"], f["exact"][:, 0])
        check("base", f["chi"], base[:, :, 2])
        check("matched", f["exact"].sum(1), base[:, :, 3])
        check("bent", f["combined"], trial[:, :, 4])
        check("delta", f["delta_chi"], trial[:, :, 4] - trial[:, :, 2])
        curves = dict(atomx=f["chi"], feff=base[:, :, 4], bent=f["combined"])
        table = np.stack(
            [
                base[:, :, 0],
                base[:, :, 1],
                f["full"],
                f["single"],
                f["chi"],
                f["combined"],
                f["residual"],
            ],
            axis=2,
        )
    csv = output / "ten.csv"
    np.savetxt(
        csv,
        table.reshape(-1, 7),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv,full,single,chi,bent,residual",
    )

    def scores(new, orig):
        for method in curves:
            for key, x in new[method].items():
                check(key, x, orig[method][key])

    for i, t in enumerate(series.T):
        scores(
            report.compare({k: v[i] for k, v in curves.items()}, target[i]),
            old["temperatures"][str(t)],
        )
    scores(
        report.compare(
            {k: v[0] - v[-1] for k, v in curves.items()}, target[0] - target[-1]
        ),
        old["cooling"],
    )
    for key, row in report.aps_check({k: v[-1] for k, v in curves.items()}).items():
        scores(row, old["aps"][key])
    paths = [
        ref,
        csv,
        archive,
        Path(__file__),
        Path(series.__file__),
        Path(report.__file__),
    ]
    return dict(
        metadata=meta, hashes={p.name: sha(p) for p in paths}, max_difference=deltas
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify(args.input, args.output)
    (args.output / "ten.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["max_difference"])
