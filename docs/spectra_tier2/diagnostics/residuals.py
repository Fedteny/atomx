"""Error identities on the existing signed spectra, without changing predictions."""

import json
from pathlib import Path

import numpy as np

from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts.tier2_cu_report import aps_check

ROOT = Path(__file__).resolve().parents[1] / "exafs"


def decompose(amplitude, r):
    a = np.asarray(amplitude)
    c = (1 + a * a - r) / (2 * a)
    # At fixed shape, 1-c² is the residual floor for any scalar.
    shape = 1 - c**2
    np.testing.assert_allclose(shape + (a - c) ** 2, r, atol=1e-12, rtol=0)
    aa, af = a
    ca, cf = c
    amp = (aa + af - ca - cf) * (aa - af)
    angle = -(aa + af) * (ca - cf)
    np.testing.assert_allclose(amp + angle, r[0] - r[1], atol=1e-12, rtol=0)
    return dict(
        A=a.tolist(),
        cosine=c.tolist(),
        R=r.tolist(),
        R_floor=shape.tolist(),
        floor_share=(shape / r).tolist(),
        delta_amplitude=amp,
        delta_angle=angle,
    )


def compare(y, z):
    r = ((z - y) ** 2).sum(axis=1) / (y @ y)
    a = np.linalg.norm(z, axis=1) / np.linalg.norm(y)
    d = decompose(a, r)
    np.testing.assert_allclose(
        d["cosine"],
        z @ y / (np.linalg.norm(z, axis=1) * np.linalg.norm(y)),
        atol=1e-14,
        rtol=0,
    )
    return d


def run():
    csv = ROOT / "six_temperatures.csv"
    table = np.loadtxt(csv, delimiter=",", skiprows=1).reshape(10, 61, 5)
    y = series.targets(foil.ARCHIVE)
    k = foil.GRID
    np.testing.assert_array_equal(
        table[:, :, 0], np.broadcast_to(series.T[:, None], y.shape)
    )
    np.testing.assert_array_equal(table[:, :, 1], np.broadcast_to(k, y.shape))
    z = table[:, :, [2, 4]].transpose(0, 2, 1) * k**2
    raw = json.loads((ROOT / "six_temperatures.json").read_text())
    result = dict(
        order=["atomx", "FEFF10"],
        source=foil.sha256(Path(__file__)),
        csv=foil.sha256(csv),
        experiments=series.DIGESTS,
    )
    for window, start in [("full", 3), ("high", 7)]:
        take = k >= start
        rows = {}
        for i, t in enumerate(series.T):
            row = compare(y[i, take], z[i][:, take])
            for j, method in enumerate(("atomx", "feff")):
                ref = raw["temperatures"][str(t)][method]
                prefix = "" if start == 3 else "high_"
                np.testing.assert_allclose(
                    [row["R"][j], row["A"][j]],
                    [ref[prefix + "R"], ref[prefix + "amplitude"]],
                    rtol=0,
                    atol=1e-13,
                )
            rows[str(t)] = row
        eps = (z - y[:, None, :])[:, :, take]
        mean = eps.mean(axis=0, keepdims=True)

        def norm(x):
            return (x * x).sum(axis=(0, 2))

        common = len(eps) * norm(mean) / norm(eps)
        np.testing.assert_allclose(
            common + norm(eps - mean) / norm(eps), 1, atol=1e-13, rtol=0
        )
        result[window] = dict(
            common_share=common.tolist(),
            temperatures=rows,
            cooling=compare((y[0] - y[-1])[take], (z[0] - z[-1])[:, take]),
        )
    aps = aps_check(dict(zip(("atomx", "feff"), table[-1, :, [2, 4]], strict=True)))
    result["APS_high"] = {}
    for ref, values in aps.items():
        a, r = np.array(
            [
                [values[key][metric] for key in ("atomx", "feff")]
                for metric in ("high_amplitude", "high_R")
            ]
        )
        result["APS_high"][ref] = decompose(a, r)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
