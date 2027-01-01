"""Retrospective ceramic validation of a film Hamiltonian, fixed wavelengths.

Independent inputs: sparse absorption at eight temperatures, fixed gas and
site, native thermal states/phonon, and optional published first-band DFT.
No wavelength translation, scale regression, optimized widths or parameters
from the comparison crystal. Integrated f is never scored against point alpha.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from atomx.constants import BOLTZMANN_EV, HARTREE_CM1, HARTREE_EV
from docs.branch_physics import (
    ce_outer,
    ce_samples,
    ce_structure,
    ce_transmit,
    ce_transmit_multi,
)
from scripts.experimental_sources import ce_temperature as obs

HERE = ce_outer.HERE
T = obs.TEMPERATURES
NM = np.array([340.0, 460.0])


def contrast(y, values):
    """Two independent channels. No baseline score for the anchor itself."""
    y, values = map(np.asarray, (y, values))
    if (
        not all(a.shape == (len(T), 2) and np.isfinite(a).all() for a in (y, values))
        or np.min(y) <= 0
    ):
        raise ValueError(
            "require two finite fixed-wavelength columns and positive data"
        )
    r = y / y[0]
    null = abs(r[1:] - 1).mean(axis=0)
    scores = []
    for j in range(2):
        v = values[:, j]
        if v.min() <= 0:
            scores.append(dict(valid=False, beats_constant=False))
            continue
        predicted = v / v[0]
        if not np.isfinite(predicted).all():
            raise ArithmeticError("undefined temperature ratio")
        mae = np.mean(abs(r[1:, j] - predicted[1:]))
        sign = (r[-1, j] - 1) * (predicted[-1] - 1) > 0
        scores.append(
            dict(
                valid=True,
                hot_over_cold=float(predicted[-1]),
                mae=float(mae),
                right_direction=bool(sign),
                beats_constant=bool(sign and mae < null[j]),
            )
        )
    return dict(channels=scores, both=all(s["beats_constant"] for s in scores))


def alpha(lines, cell_A, ce_per_formula=0.003):
    """Decompose the dissipated power by Im epsilon, with a common wave index.

    alpha(Ce) + alpha(host in doped medium) = 4 pi x Im n.
    Subtracting the blank can retain a dispersive difference, even if
    Im chi_Ce vanishes. Units are inverse centimetres throughout.
    """
    x = 1e7 / NM
    n0 = ce_transmit.index(NM)
    chi = ce_transmit.susceptibility(
        lines, x, 8 * ce_per_formula / (cell_A * 1e-10) ** 3
    )
    n = np.sqrt(n0**2 + chi)
    scale = 2 * np.pi * x / n.real
    ion = scale * chi.imag
    host = scale * (n0**2).imag
    total = 4 * np.pi * x * n.imag
    blank = 4 * np.pi * x * n0.imag
    if not (
        np.isfinite(n).all()
        and np.all(ion >= 0)
        and np.allclose(ion + host, total, rtol=1e-12, atol=0)
    ):
        raise ArithmeticError("non-passive or inconsistent optical response")
    return dict(
        total=total, ce=ion, blank=blank, excess=total - blank, dispersion=host - blank
    )


def predict(d, mode):
    """Freeze populations or vibrational distributions independently at 123 K."""
    rows = [ce_transmit.resolved(d, mode, t) for t in T]
    if not all(
        [(r["i"], r["j"]) for r in row] == list(np.ndindex(7, 2)) for row in rows
    ):
        raise ValueError("branch assignment changed")
    cases = {}
    for name in ("native", "cold_electrons", "cold_phonons", "dft_first"):
        series = []
        for t, row in zip(T, rows, strict=True):
            if name == "dft_first":
                lines = ce_transmit_multi.transfer(row, t)
            else:
                pop = rows[0] if name == "cold_electrons" else row
                bands = rows[0] if name == "cold_phonons" else row
                lines = [
                    dict(b, population=p["population"])
                    for b, p in zip(bands, pop, strict=True)
                ]
            series.append(alpha(lines, mode["cell_A"]))
        cases[name] = {k: np.stack([s[k] for s in series]).tolist() for k in series[0]}
    # Intrinsic area control, ordered 340 then 460 (opposite the energy order).
    area = np.array([ce_samples.thermal(d, t)["area"][::-1] for t in T])
    f = np.array(d["models"]["dynamic"]["f"])
    delta = d["initial_cm1"][1] * HARTREE_EV / HARTREE_CM1
    return dict(
        absorption_cm_1=cases,
        window_f=area.tolist(),
        delta_meV=1000 * delta,
        second_over_first_doublet_f=(f[1, ::-1] / f[0, ::-1]).tolist(),
        integral_hot_cold_ratio=(area[-1] / area[0]).tolist(),
        points=[
            dict(S=r["S"], sigma_cm1=r["sigma"], center_cm1=r["center"])
            for r in rows[0][:2]
        ],
    )


def evaluate(prediction, y):
    result = {}
    for case, signals in prediction["absorption_cm_1"].items():
        total = np.asarray(signals["total"])
        result[case] = dict(
            scores={k: contrast(y, signals[k]) for k in ("total", "excess", "ce")},
            ratio_340_460=(total[:, 0] / total[:, 1]).tolist(),
            ce_fraction_hot=(np.array(signals["ce"])[-1] / total[-1]).tolist(),
        )
    return result


def paper():
    """Arjoca et al., Eq. (2). External fit only, never enters prediction."""
    x = np.exp(-0.052 / (BOLTZMANN_EV * np.array([77.0, 295.0, 473.0])))
    a = (1 + x[:, None] * np.array([4.2, 0.23])) / (1 + x[:, None])
    return dict(
        doi="10.1088/2053-1591/2/5/055503",
        type="published fit, Eq. 2",
        delta_meV=52,
        relative_intensities=[4.2, 0.23],
        cold_room_ratio=(a[0, 0] * a[1, 1]) / (a[0, 1] * a[1, 0]),
    )


def observation(y):
    normalized = y / y[0]
    return dict(
        scan=obs.SCAN,
        temperature_K=T,
        nm=NM.tolist(),
        hot_over_cold=normalized[-1].tolist(),
        endpoint_340_460=(y[[0, -1], 0] / y[[0, -1], 1]).tolist(),
        constant_mae=np.mean(abs(normalized[1:] - 1), axis=0).tolist(),
    )


def report(db):
    hashes = {}

    def pin(p):
        path = Path(p).resolve()
        hashes[str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)

    for module in (
        __file__,
        obs.__file__,
        obs.FACTS,
        ce_samples.__file__,
        ce_transmit.__file__,
        ce_transmit_multi.__file__,
        HERE / "ce_transmit_yag.json",
        HERE / "ce_transmit_phonons.json",
    ):
        pin(module)

    def read(key):
        path = HERE / f"ce_{key}.json"
        pin(path)
        return json.loads(path.read_bytes())

    modes = read("transmit_modes")["modes"]
    predictions = {}
    for size, key in [("8", "light_film"), ("16", "joint_light_film")]:
        light = read(key)
        mode = modes[size]
        frame = light["frame"]
        if not (
            mode["cluster"] == int(size)
            and all(
                p["ion_reference"] == frame["reference"]
                and p["radial_sha"] == frame["radial_sha"]
                and p["geometry"]["geometry"] == "film"
                and p["geometry"]["cell_A"] == mode["cell_A"]
                for p in mode["points"]
            )
        ):
            raise ValueError("changed frame")
        predictions[size] = predict(light["prediction"]["thermal"], mode)
    y = obs.read(db)
    return dict(
        sha256=hashes,
        observed=observation(y),
        predictions=predictions,
        comparison={s: evaluate(p, y) for s, p in predictions.items()},
        crystal_fit=paper(),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], report(Path(sys.argv[1])))
