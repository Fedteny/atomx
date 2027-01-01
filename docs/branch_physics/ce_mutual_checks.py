"""Replay specimen identity, two-band positions and the same-film area check.

Run after ce_mutual_panel indices 0..3 have been written to mutual{i}.json.
The reference measurement has two reported positions and one digitization
of the same film. They are not independent realizations.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from docs.branch_physics import (
    ce_mutual_panel as panel,
)
from docs.branch_physics import (
    ce_outer,
    ce_structure,
    ce_weight,
)

HERE = ce_outer.HERE


def check_ground(g):
    a, b = g["clamped"], g["free"]
    if not (
        g["dipoles"] == 152
        and g["naux"] == 2774
        and g["Al"] == 14
        and g["Y"] == 12
        and g["ion"]["count"] == 8
        and abs(g["ion"]["electrons"] - 80) < 1e-9
        and g["gas"]["electrons"] == g["ghost"]["electrons"] == 26
        and g["ghost"]["nao"] == g["nao"]
        and g["ghost"]["naux"] == g["naux"]
        and a["clamped"] == 40
        and b["clamped"] == 0
        and a["frozen_gradient_Ha"] > 1e-10
        and b["frozen_gradient_Ha"] == 0
        and abs(b["initial_Ha"] - a["energy_Ha"]) < 1e-8
        and g["response"]["energy_Ha"] == b["energy_Ha"] - a["energy_Ha"] < 0
        and g["response"]["orthogonality"] < 1e-10
        and g["response"]["min_cos2"] > 0.5
    ):
        raise ValueError("incorrect parent state or response")
    for v in (a, b):
        if not (
            abs(v["electrons"] - 186) < 1e-9
            and v["metric"] < 1e-9
            and v["orthogonality"] < 1e-10
            and v["retained_gradient_Ha"] < 1e-10
            and v["dipole_residual"] < 1e-10
            and v["idempotency"] < 1e-8
            and v["relaxed_gap_Ha"] > 0
            and v["fock_residual_Ha"] < 1e-8
            and v["energy_residual_Ha"] < 1e-8
        ):
            raise ValueError("failed stationary solution")


def compare(rows):
    ref = json.loads((HERE / "ce_ionpanel.json").read_bytes())
    source = {v["structure"]["geometry"]: v for v in ref["rows"]}
    weight = json.loads((HERE / "ce_weight.json").read_bytes())
    positions = []
    pairs = {}
    for i, (r, (name, basis)) in enumerate(zip(rows, panel.CONFIGS, strict=True)):
        old = source[name]
        g = r["ground"]
        check_ground(g)
        if not (
            r["index"] == i
            and r["inner"] == panel.INNER == old["basis"]
            and r["outer"] == basis == g["ion"]["basis"]
            and all(
                r[k] == old[k]
                for k in (
                    "structure",
                    "site_sha256",
                    "aux",
                    "radial_sha",
                    "ion_reference",
                )
            )
            and r["overlap"]["retained"]
            and min(np.array(r["overlap"]["doublet_cos2"])[[0, 7, 8]].ravel()) > 0.5
        ):
            raise ValueError("unmatched geometry, gas state or attachment")
        obs = np.array(old["variants"][0]["bands"][name]["observed_cm1"])
        positions.append(obs)
        for state in ("clamped", "free"):
            v = r["variants"][state]
            b = v["bands"]
            f = ce_weight.ratio(b)
            pred = np.array(b["bands_cm1"][:2])
            err = pred - obs
            score = v["score"]
            if not (
                f == v["ratio"]
                and np.array_equal(obs, score["observed_cm1"])
                and np.array_equal(err, score["error_cm1"])
                and np.array_equal(err / obs, score["relative"])
                and v["replay"]["bands_cm1"] < 1e-7
                and v["replay"]["oscillator_strength"] < 1e-10
            ):
                raise ValueError("changed optical score")
            out = pairs.setdefault(basis, {}).setdefault(state, {})
            out[name] = dict(
                bands_cm1=pred.tolist(),
                ratio=f,
                inside_one_percent=bool(np.all(abs(err / obs) <= 0.01)),
            )
            if name == "film":
                out["film"]["relative_to_area"] = {
                    k: f / v["ratio"] - 1 for k, v in weight["backgrounds"].items()
                }
                out["efg_minus_film_cm1"] = np.subtract(
                    out["paterek"]["bands_cm1"], pred
                ).tolist()
    if not (
        rows[0]["ground"]["basis_sha256"]
        == rows[1]["ground"]["basis_sha256"]
        != rows[2]["ground"]["basis_sha256"]
        == rows[3]["ground"]["basis_sha256"]
        and all(
            rows[i]["ground"]["geometry_sha256"]
            == rows[i + 2]["ground"]["geometry_sha256"]
            for i in (0, 1)
        )
    ):
        raise ValueError("changed variational spaces")
    return dict(
        efg_minus_film_observed_cm1=(positions[0] - positions[1]).tolist(),
        film_scan=weight["scan_id"],
        film_area={k: v["ratio"] for k, v in weight["backgrounds"].items()},
        predictions=pairs,
    )


def collect(db, folder):
    rows = [
        json.loads((folder / f"mutual{i}.json").read_bytes())
        for i in range(len(panel.CONFIGS))
    ]
    sources = [r.pop("source") for r in rows]
    s = sources[0]
    if not all(v == s for v in sources) or panel.source()["sha256"] != s["sha256"]:
        raise ValueError("different source or runtime")
    weight = ce_weight.report(db)
    if json.loads((HERE / "ce_weight.json").read_bytes()) != weight:
        raise ValueError("different film observation")
    for source, digest in weight["sha256"].items():
        if s["sha256"].setdefault(source, digest) != digest:
            raise ValueError("changed film input")
    for f in [
        __file__,
        ce_weight.__file__,
        HERE / "ce_ionpanel.json",
        HERE / "ce_weight.json",
    ]:
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    s["pyscf"] = version("pyscf")
    return dict(source=s, rows=rows, summary=compare(rows))


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], collect(sys.argv[1], Path(sys.argv[2])))
