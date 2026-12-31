"""New-element line checks kept apart from the development panel.

Chantler et al., New J. Phys. 16, 123037 (2014), Table 2. Include every
w and y record for Ti and Fe, not just the nearest or the most precise.
Different measurements of the same line are not distinct transitions.
"""

import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV as HA
from docs.gw_p0 import ar
from docs.nist_causal import gw, gw_score
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
PAPER = "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912845#page=9"
# Table row, Z, upper state, central eV, published error eV, paper reference.
LINES = (
    (20, 22, "w", 4750.1702, 0.9100, 28),
    (21, 22, "w", 4749.7335, 0.1662, 35),
    (22, 22, "w", 4749.8520, 0.0720, 8),
    (24, 22, "y", 4727.0667, 0.1000, 9),
    (35, 26, "w", 6700.7617, 0.3621, 29),
    (36, 26, "w", 6700.7254, 0.2010, 35),
    (37, 26, "w", 6700.9000, 0.2680, 18),
    (38, 26, "w", 6700.4025, 0.3172, 36),
    (40, 26, "y", 6667.5000, 0.2667, 18),
)
# Artemyev et al. baseline inferred from Table 2 (energy minus discrepancy).
COMPARATOR = {
    (22, "w"): 4749.6441,
    (22, "y"): 4726.9373,
    (26, "w"): 6700.4347,
    (26, "y"): 6667.5786,
}
STAGES = ("dc", "breit", "recoil", "qed")
FROZEN = {
    14: "d0ea3fa72e4762ce9125416d387ea65c7d4824cf82552bfc4ad2068ff2b54b08",
    22: "515fc4d6150adeb73b3cf2e714e200bbf03288644363c988f61649ad93093b5e",
    26: "56238be6a46638eadf533dc46935d1296391b743618c96cc5109badd71c65ab4",
}


def table():
    path = HERE / "ar.json"
    data = json.loads(path.read_bytes())
    if data["sources"] != ar.sources():
        raise ValueError("source drift")
    main = {r["mesh"][0]: r for r in data["cases"] if r["mesh"][1:] == [5, 14]}
    if set(main) != set(ar.MASSES):
        raise ValueError("prediction panel")
    for z, row in main.items():
        if row["holdout"] != (z in FROZEN):
            raise ValueError("changed reference split")
        for t in STAGES:
            s = row["stages"][t]
            if np.any(np.diff(s["omega"]) <= 0) or any(
                s["strength"][i] <= s["strength"][i - 1] for i in (1, 3)
            ):
                raise ArithmeticError("resolve root identities explicitly")
    for z, digest in FROZEN.items():
        raw = json.dumps(main[z], allow_nan=False) + "\n"
        from hashlib import sha256

        if sha256(raw.encode()).hexdigest() != digest:
            raise ValueError(f"prediction changed for Z={z}")

    def energy(z, idx):
        return {k: HA * main[z]["stages"][k]["omega"][idx] for k in STAGES}

    new = []
    for number, z, line, target, u, ref in LINES:
        idx = {"w": 1, "y": 0}[line]
        pred = energy(z, idx) | {"artemyev": COMPARATOR[z, line]}
        err = {k: v - target for k, v in pred.items()}
        new.append(
            dict(
                number=number,
                z=z,
                line=line,
                target=target,
                u=u,
                ref=ref,
                computed_eV=pred,
                error_eV=err,
                inside=abs(err["qed"]) <= u,
            )
        )
    groups = sorted(set((r["z"], r["line"]) for r in new))

    def metrics(rows, stage):
        e = [abs(r["error_eV"][stage]) for r in rows]
        return dict(mae_eV=float(np.mean(e)), maximum_eV=max(e))

    independent = {}
    for m in (*STAGES, "artemyev"):
        # Equal line weight, averaging the absolute deviations across observations first.
        by_line = [
            metrics([r for r in new if (r["z"], r["line"]) == g], m)["mae_eV"]
            for g in groups
        ]
        independent[m] = metrics(new, m) | dict(
            equal_line_mae_eV=float(np.mean(by_line))
        )
    old = []
    targets = gw_score.observed()
    for z in gw.MASSES:
        for i, t in enumerate(targets[z]):
            idx = 2 * i + 1
            f = t["recommended_f"]
            old.append(
                dict(
                    z=z,
                    n=i + 2,
                    target=t["eV"],
                    u=t["unc_eV"],
                    ref=t["ref"],
                    error_eV={m: v - t["eV"] for m, v in energy(z, idx).items()},
                    error_f={
                        m: main[z]["stages"][m]["strength"][idx] - float(f)
                        for m in STAGES
                    }
                    if f
                    else {},
                )
            )
    dev = {}
    for m in STAGES:
        dev[m] = metrics(old, m) | dict(
            mae_f=np.mean([abs(r["error_f"][m]) for r in old if r["error_f"]]),
            inside=sum(
                r["u"] is not None and abs(r["error_eV"][m]) <= r["u"] for r in old
            ),
            improved=sum(abs(r["error_eV"][m]) < abs(r["error_eV"]["dc"]) for r in old),
        )
    return dict(
        reference=PAPER,
        inputs={
            q.name: xes.digest(q)
            for q in (path, Path(__file__), Path(gw_score.__file__))
        },
        frozen={str(z): digest for z, digest in FROZEN.items()},
        unscored={"Si_XIII_w": energy(14, 1)},
        new=new,
        independent=independent,
        development=old,
        dev=dev,
    )


if __name__ == "__main__":
    results = table()
    print(results["dev"], results["independent"])
    (HERE / "lines.json").write_text(json.dumps(results, allow_nan=False) + "\n")
