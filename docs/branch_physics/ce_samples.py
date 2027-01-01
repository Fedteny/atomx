"""Cross-check reference identities and predict a fixed-lattice cooling contrast.

Two temperatures are specified before inspecting the cooling contrast. No
broadening, window adjustment, film transfer or spectrum fit. The separate
CeO16 and strained-CeO8 experiments never supply increments to the optics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from atomx.constants import BOLTZMANN_EV, HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_outer, ce_structure, ce_twin, ce_weight

HERE = ce_outer.HERE


def thermal(data, kelvin):
    """Reconstruct populations and finite windows without the propagation code."""
    split = np.asarray(data["initial_cm1"])
    wavenumber = np.asarray(data["lines_cm1"])
    strength = np.asarray(data["models"]["dynamic"]["f"])
    if not (
        np.isfinite(kelvin)
        and kelvin > 0
        and split.shape == (7,)
        and split[0] == 0
        and np.all(np.diff(split) > 0)
        and wavenumber.shape == strength.shape == (7, 2)
        and np.all(np.isfinite(strength))
        and np.all(strength >= 0)
        and np.all(wavenumber > 0)
        and np.max(abs(wavenumber + split[:, None] - wavenumber[0])) < 1e-7
    ):
        raise ValueError("expected ordered doublets with identical two final states")
    p = np.exp(-split * (HARTREE_EV / HARTREE_CM1) / (kelvin * BOLTZMANN_EV))
    p /= p.sum()
    contribution = []
    for lo, hi in ce_weight.WINDOWS:
        mask = (wavenumber <= 1e7 / lo) & (wavenumber > 1e7 / hi)
        contribution.append(p * np.sum(strength * mask, axis=1))
    area = np.sum(contribution, axis=1)
    if not np.all(area > 0):
        raise ArithmeticError("empty window")
    return dict(
        population=p.tolist(),
        area=area.tolist(),
        ratio=float(area[1] / area[0]),
        second_fractions=(contribution[1] / area[1]).tolist(),
    )


def cooling(row):
    d = row["prediction"]["thermal"]
    cold = thermal(d, 77.0)
    room = thermal(d, 295.0)
    np.testing.assert_allclose(room["population"], d["population"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        room["area"], d["models"]["dynamic"]["windows"], atol=1e-13, rtol=0
    )
    return dict(cold=cold, room=room, cold_over_room=cold["ratio"] / room["ratio"])


def verify():
    sha = {}

    def pin(p, expected=None):
        name = str(p.resolve().relative_to(ce_outer.ROOT))
        signature = ce_structure.sha(p)
        if (expected is not None and signature != expected) or sha.setdefault(
            name, signature
        ) != signature:
            raise ValueError(f"changed input {name}")

    def visit(r):
        if isinstance(r, list):
            for v in r:
                visit(v)
        if isinstance(r, dict):
            for k, v in r.items():
                if k == "sha256" and isinstance(v, dict):
                    for name, h in v.items():
                        pin(ce_outer.ROOT / name, h)
                else:
                    visit(v)

    def read(key):
        path = HERE / f"ce_{key}.json"
        pin(path)
        r = json.loads(path.read_bytes())
        visit(r)
        return r

    pin(Path(__file__))
    panel = read("ionpanel")
    by_name = {row["structure"]["geometry"]: row for row in panel["rows"]}
    strain, mutual, weight = read("strain"), read("mutual"), read("weight")
    clock = read("crossover")
    if any(clock[k] != v for k, v in ce_twin.ratios(clock["runs"]).items()):
        raise ValueError("changed clock reductions")
    temp = {}
    residual = []
    ref = clock["runs"][0]["ion"]["reference"]
    for key in ("film", "film_aug", "paterek"):
        row = read("light_" + key)
        name = "film" if key.startswith("film") else key
        frame = row["frame"]
        if (
            frame["reference"] != ref
            or frame["key"] != key
            or frame["exterior"]["count"] != 32
        ):
            raise ValueError("changed ion or exterior")
        for item in [
            frame,
            *[m for m in mutual["rows"] if m["structure"]["geometry"] == name],
        ]:
            if any(
                item[k] != by_name[name][k]
                for k in ("site_sha256", "radial_sha", "aux")
            ):
                raise ValueError("different structure or radial space")
        if key != "film_aug":
            np.testing.assert_allclose(
                row["prediction"]["bands_cm1"],
                strain["scores"]["free" if name == "film" else "efg"]["bands_cm1"],
                atol=1e-6,
                rtol=0,
            )
        if name == "film":
            temp[key] = cooling(row)
        residual.extend(
            max(x["residual"]) for axis in row["checks"]["axes"] for x in axis
        )
    gap = strain["efg_minus_film_cm1"]
    expected = mutual["summary"]["efg_minus_film_observed_cm1"]
    ratios = {k: r["ratio"] for k, r in weight["backgrounds"].items()}
    if not (
        gap["observed"] == expected
        and max(residual) < 1e-10
        and ratios == strain["film_area"] == mutual["summary"]["film_area"]
        and weight["scan_id"] == mutual["summary"]["film_scan"]
    ):
        raise ValueError("experiment or numerical checks differ")
    runs = clock["runs"]
    a, b = ([runs[j] for j in ix] for ix in ([0, 3], [1, 2]))

    def mean(rows, path):
        values = rows
        for k in path.split("."):
            values = [r[k] for r in values]
        return sum(values) / len(values)

    times = {}
    for k in (
        "wall_s",
        "cpu_s",
        "exterior.direct_s",
        "ground.ghost.scf_s",
        "ground.ghost.total_s",
        "ground.host.scf_s",
        "ion.timing.wall_s",
        "ground.wait_field_s",
    ):
        times[k] = [mean(x, k) for x in [a, b]]
    if len({r["database_sha256"] for r in runs}) != 1 or not all(
        r["ion"]["reference"] == ref for r in runs
    ):
        raise ValueError("mixed ABBA runs")
    return dict(
        sha256=sha,
        position_gap_cm1=gap,
        area_ratio=ratios,
        cooling=temp,
        max_response_residual=max(residual),
        seconds=times,
        load_ok=clock["load_ok"],
        tenfold=clock["tenfold"],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[1], verify())
