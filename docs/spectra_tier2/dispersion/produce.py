"""Independent full-grid Cu transfer with a frozen finite-q pole model."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.scattering import electron_gas, many_pole
from scripts import cu_k_solid as solid
from scripts import tier2_cu_predict as cu

DIGESTS = {
    32: "ebd57527eb57594e746b98128b91a455dccf607b546087e2521191b513d17828",
    64: "d232f2f7406ec9341de1878aab19de40de775c61745fd507806746491871be79",
}
TEMPS = (11, 50, 100, 150, 175, 200, 225, 250, 275, 293)


def produce(path, output):
    digest = cu.foil.sha256(path)
    if digest not in DIGESTS.values():
        raise ValueError("unexpected Cu phase archive")
    with np.load(path) as f:
        bins = int(f["bins"])
        if str(f["dispersion"]) != "thomas_fermi" or digest != DIGESTS[bins]:
            raise ValueError("inconsistent pole model")
        np.testing.assert_array_equal(f["k"], cu.GRID)
        args = {"ip16_32_" + key: f[key] for key in (*cu.VECTORS, *cu.SITE_TABLES)}
        xyz, p, d, decay = cu.shells.electronic_inputs(args, 8, 12)
        phases = np.stack([f[key][:, :13] for key in cu.SITE_TABLES], axis=1)
        np.testing.assert_array_equal(d[:, [0, 1, -1]], phases)
        meta = {
            key: f[key].item()
            for key in ("dispersion", "kf", "bins", "fields_sha256", "optical_sha256")
        }
        meta["sha256"] = digest
        meta["radial"] = {
            k: float(abs(np.sin(f["fine_" + k] - f["spin_" + k][::30])).max())
            for k in cu.SITE_TABLES
        }
        if max(meta["radial"].values()) >= 0.001:
            raise ArithmeticError("radial gate")
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                solid,
                cu,
                cu.shells,
                cu.closed_paths,
                cu.debye,
                cu.bend,
                cu.real_space,
                cu.reciprocal,
                many_pole,
                electron_gas,
            )
        ),
    ]
    sources = {z.name: cu.foil.sha256(z) for z in files}
    temps = TEMPS if bins == 32 else (11, 293)
    inputs = (xyz, p, d, decay)
    paths = cu.closed_paths.closed_paths_temperatures(
        *inputs, temperatures_K=temps, half_length_A=8, max_legs=6
    )
    results = cu.propagate_series(inputs, temps, "reciprocal")
    rows = []
    for t, entry, result in zip(temps, paths, results, strict=True):
        np.testing.assert_array_equal(entry["count"], cu.COUNT)
        np.testing.assert_array_equal(entry["classes"], cu.CLASSES)
        base = cu.shells.assemble(xyz, result, entry)
        correction = cu.bend.correction(t, p, phases, decay)
        rows.append(
            np.stack(
                (
                    np.full_like(p, t),
                    cu.GRID,
                    result.single,
                    result.full,
                    base["chi"],
                    correction,
                    base["chi"] + correction,
                    result.residual,
                ),
                axis=1,
            )
        )
        print(t, result.residual.max(), flush=True)
    if not np.isfinite(rows).all() or sources != {
        z.name: cu.foil.sha256(z) for z in files
    }:
        raise ArithmeticError("nonfinite output or sources changed")
    csv = output / f"tf{bins}.csv"
    np.savetxt(
        csv,
        np.vstack(rows),
        delimiter=",",
        comments="",
        header="T_K,k_Ainv,single,full,chi,delta_chi,combined,residual",
    )
    meta.update(
        sources=sources,
        csv_sha256=cu.foil.sha256(csv),
        count=cu.COUNT,
        channels=results[0].channels,
    )
    (output / f"tf{bins}.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    produce(args.archive, args.output)
