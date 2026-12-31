"""Fixed matching and separate experimental, recommended and sum-rule tests."""

import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV as HA
from docs.gw_dyson import atomic, pair
from docs.gw_dyson import observations as obs
from docs.nist_causal import gw, gw_score
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
METHODS = ("tdhf", "bse", "separate", "coherent", "pair")


def load(module):
    path = Path(module.__file__).with_suffix(".json")
    data = json.loads(path.read_bytes())
    if data["sources"] != module.sources():
        raise ValueError(f"Changed sources: {path.name}")
    return data


def _lines(spectrum, count=2):
    selected = []
    for left in range(0, 2 * count, 2):
        f = spectrum["strength"]
        i = left + int(f[left + 1] > f[left])
        w = spectrum["omega"][i]
        line = dict(index=i, energy_eV=w * HA, f=f[i])
        if "ionization" in spectrum:
            line.update(
                bound=w < spectrum["ionization"],
                weight=spectrum["primary_weight"][i],
                projected_f=spectrum["primary_strength"][i],
                cross=spectrum["interference"][i],
            )
        selected.append(line)
    return selected


def _drift(series):
    base = series[0]
    return {
        q: max(
            abs(x[q] - y[q])
            for run in series[1:]
            for x, y in zip(base, run, strict=True)
        )
        for q in ("energy_eV", "f")
    }


def _summary(table, method):
    wins, gains, robust, inside, et, ft = 0, 0, 0, 0, [], []
    for row in table:
        e = row["error_eV"]
        u = row["uncertainty_eV"]
        et.append(abs(e[method]))
        wins += int(abs(e[method]) < abs(e["bse"]))
        if u:
            robust += int(all(abs(e[method] - s) < abs(e["bse"] - s) for s in (-u, u)))
            inside += int(abs(e[method]) <= u)
        if row["error_f"]:
            f = row["error_f"]
            ft.append(abs(f[method]))
            gains += int(abs(f[method]) < abs(f["bse"]))
    return dict(
        mae_eV=np.mean(et),
        max_eV=max(et),
        mae_f=np.mean(ft),
        wins_vs_bse=wins,
        wins_f_vs_bse=gains,
        endpoint_wins=robust,
        inside=inside,
    )


def scores():
    dc, polar, ci = (load(m) for m in (gw, atomic, pair))
    if (
        not [r["mesh"] for r in dc["cases"]]
        == [r["mesh"] for r in polar["cases"]]
        == [list(j) for j in atomic.JOBS]
    ):
        raise ValueError("incomplete series")
    if [tuple(r["mesh"] + [r["residual_p"]]) for r in ci["cases"]] != pair.JOBS:
        raise ValueError("incomplete pair series")
    shifts = {}
    selected = {}
    hashes = {}
    he = {}
    for a, b in zip(dc["cases"], polar["cases"], strict=True):
        z, n, l = a["mesh"]
        hashes[z, n, l] = a["spinors"]
        if a["spinors"] != b["spinors"]:
            raise ValueError("different spinors")
        for label, row in zip(
            METHODS[:4],
            (a["tdhf"], a["bse"], b["separate"], b["coherent"]),
            strict=True,
        ):
            selected.setdefault((label, z), []).append(_lines(row))
            if (z, n, l) == (2, 100, 5):
                he[label] = row
    tails = []
    for row in ci["cases"]:
        z, l, n = row["mesh"]
        if l != 4 and hashes[z, 100, l] != row["spinors"]:
            raise ValueError("different parent spinors")
        lines = _lines(row)
        if not all(line["bound"] for line in lines):
            raise ArithmeticError("unbound 2p/3p candidate")
        if not row["residual_p"]:
            selected.setdefault(("pair", z), []).append(lines)
        if z == 2:
            if (l, n) == pair.MESH[0] and not row["residual_p"]:
                he["pair"] = row
            more = _lines(row, 4)
            for i, t in enumerate(more[2:], 4):
                if t["bound"]:
                    t.update(
                        error_eV=t["energy_eV"] - obs.HE_E_HIGH[i].value,
                        error_f=t["f"] - obs.HE_F_HIGH[i].value,
                    )
            tails.append(
                dict(
                    lmax=l,
                    radial=n,
                    residual_p=row["residual_p"],
                    candidates=more,
                    threshold_eV=row["ionization"] * HA,
                )
            )
    for m in METHODS:
        shifts[m] = {str(z): _drift(selected[m, z]) for z in gw.MASSES}
    table = []
    targets = gw_score.observed()
    for z in gw.MASSES:
        for i, t in enumerate(targets[z]):
            values = {m: selected[m, z][0][i] for m in METHODS}
            f = t["recommended_f"]
            table.append(
                dict(
                    z=z,
                    n=i + 2,
                    ref=t["ref"],
                    target_eV=t["eV"],
                    uncertainty_eV=t["unc_eV"],
                    recommended_f=f,
                    tp_ref=t["tp_ref"],
                    values=values,
                    error_eV={m: v["energy_eV"] - t["eV"] for m, v in values.items()},
                    error_f={m: v["f"] - float(f) for m, v in values.items()}
                    if f
                    else {},
                )
            )
    moments = {}
    for m, row in he.items():
        lines = _lines(row)
        moments[m] = dict(
            f=[t["f"] for t in lines],
            error_f=[t["f"] - obs.HE_F[n].value for n, t in enumerate(lines, 2)],
            alpha=row["alpha"],
            error_alpha=row["alpha"] - obs.HE_ALPHA.value,
            fsum=row["fsum"],
        )
    charged = polar["cases"][0]["charged"]
    ion = dict(
        gw_eV=-HA * charged["energy"],
        gw_Z=charged["weight"],
        pair_eV=HA * he["pair"]["ionization"],
        pair_weight=he["pair"]["removal_weight"],
        target_eV=obs.HE_IP.value,
    )
    hashes = {
        p.name: xes.digest(p)
        for p in (
            HERE / "atomic.json",
            HERE / "pair.json",
            gw.OUT,
            Path(obs.__file__),
            Path(gw_score.__file__),
            Path(__file__),
        )
    }
    return dict(
        inputs=hashes,
        metrics={m: _summary(table, m) for m in METHODS},
        table=table,
        helium=moments,
        removal=ion,
        drifts=shifts,
        rydberg=tails,
    )


if __name__ == "__main__":
    result = scores()
    print(
        json.dumps({k: result[k] for k in ("metrics", "helium", "removal")}, indent=2)
    )
    (HERE / "score.json").write_text(json.dumps(result, allow_nan=False) + "\n")
