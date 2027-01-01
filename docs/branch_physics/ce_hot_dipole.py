"""Partial non-Condon check. Same wavelengths and states as ce_thermal.

The derivative is of the bare E1 amplitude only. Use the displacement
cross term with the screened center. No derivative of screening is known.
"""

import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import ce_structure, ce_transmit
from docs.branch_physics import ce_thermal as th


def partial(thermal, mode):
    series = []
    for t in th.T:
        lines = ce_transmit.resolved(thermal, mode, t, ht=True)
        fine = th.alpha(lines, mode["cell_A"])
        coarse = th.alpha(
            ce_transmit.resolved(thermal, mode, t, ht=True, nmax=96), mode["cell_A"]
        )
        for k in ("total", "ce"):
            np.testing.assert_allclose(coarse[k], fine[k], rtol=1e-9, atol=1e-12)
        series.append(fine)
    return {k: np.stack([s[k] for s in series]).tolist() for k in series[0]}


def run(db):
    paths = [Path(__file__), Path(th.__file__), Path(ce_transmit.__file__)]

    def read(key):
        path = th.HERE / f"ce_{key}.json"
        paths.append(path)
        return json.loads(path.read_bytes())

    baseline = read("thermal")
    modes = read("transmit_modes")["modes"]
    film = read("transmit")["results"]
    predictions = {}
    for size, key in [("8", "light_film"), ("16", "joint_light_film")]:
        t = read(key)["prediction"]["thermal"]
        predictions[size] = partial(t, modes[size])
    y = th.obs.read(db)
    if json.loads(json.dumps(th.observation(y))) != baseline["observed"]:
        raise ValueError("different thermal observations")
    comparison = th.evaluate(dict(absorption_cm_1=predictions), y)
    for size, a in comparison.items():
        b = baseline["comparison"][size]["native"]
        scenarios = film[size]["scenarios"]

        def ratio(tag, scenarios=scenarios):
            case = scenarios[tag]["films"][1]
            if case["thickness_um"] != 10:
                raise ValueError("changed film scenario")
            return case["substrate_blank"]["sampled"]["ratio"]

        target = film[size]["observed"]["ratio"]
        before, after = ratio("condon_295"), ratio("bare_slope_295")
        a["closer_to_film_ratio"] = (
            before is not None
            and after is not None
            and abs(after - target) < abs(before - target)
        )
        a["total_mae_change"] = [
            u["mae"] - v["mae"]
            for u, v in zip(
                a["scores"]["total"]["channels"],
                b["scores"]["total"]["channels"],
                strict=True,
            )
        ]
    return dict(
        sha256={
            str(p.resolve().relative_to(th.ce_outer.ROOT)): ce_structure.sha(p)
            for p in paths
        },
        absorption_cm_1=predictions,
        comparison=comparison,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
