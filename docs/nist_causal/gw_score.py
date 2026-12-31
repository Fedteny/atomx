"""Unshifted E1 line errors with no matching to measured energies."""

import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV, HC_EV_NM
from docs.nist_causal import gw
from scripts.experimental_sources import atomic

METHODS = ("tdhf", "tda", "bse")
AR = "https://arxiv.org/pdf/1802.05970#page=23"


def load(name):
    return json.loads((gw.HERE / (name + ".json")).read_bytes())


def observed():
    result = {}
    for v in atomic.reviewed().values():
        z = v["Z"]
        result.setdefault(z, []).append(v)
    if result.keys() != set(gw.MASSES) | {10}:
        raise ValueError("species")
    for z, rr in result.items():
        rr.sort(key=lambda x: -float(x["observed_nm"]))
        for i, d in enumerate(rr):
            d["eV"] = HC_EV_NM / float(d["observed_nm"])
            d["unc_eV"] = (
                d["eV"] * float(d["unc_nm"]) / float(d["observed_nm"])
                if d["unc_nm"]
                else None
            )
            d["asd_ref"] = d["ref"]
            if (z, i) == (18, 0):
                if (d["lower"], d["upper"]) != ("018017.000001", "018017.000007"):
                    raise ValueError("Ar w identity")
                d.update(eV=3139.5927, unc_eV=0.008, ref=AR)
    return result


def lines(row, ne=False):
    out = {}
    for tag in METHODS:
        f = row[tag]["strength"]
        if len(f) != 4:
            raise ValueError("missing roots")
        ids = [0, 1] if ne else [i + int(f[i + 1] > f[i]) for i in (0, 2)]
        out[tag] = dict(
            roots=ids,
            eV=[HARTREE_EV * row[tag]["omega"][i] for i in ids],
            f=[f[i] for i in ids],
        )
    return out


def scores():
    d = load("gw")
    if d["sources"] != gw.sources() or [r["mesh"] for r in d["cases"]] != [
        [z, *mesh] for mesh in gw.MESH for z in gw.MASSES
    ]:
        raise ValueError("changed GW archive")
    obs = observed()
    table = []
    drifts = {}
    for r in d["cases"]:
        z, n, l = r["mesh"]
        data = lines(r)
        if (n, l) == gw.MESH[0]:
            for i, target in enumerate(obs[z]):
                e = target["eV"]
                f = target["recommended_f"]
                errors = {k: v["eV"][i] - e for k, v in data.items()}
                strengths = (
                    {k: v["f"][i] - float(f) for k, v in data.items()} if f else {}
                )
                u = target["unc_eV"]
                bounds = (
                    [
                        abs(errors["tdhf"] - shift) - abs(errors["bse"] - shift)
                        for shift in (-u, u)
                    ]
                    if u
                    else None
                )
                table.append(
                    dict(
                        z=z,
                        shell=i + 2,
                        target=e,
                        unc=target["unc_eV"],
                        ref=target["ref"],
                        facts=target,
                        roots={k: v["roots"][i] for k, v in data.items()},
                        improvement_at_endpoints_eV=bounds,
                        error_eV=errors,
                        error_f=strengths,
                    )
                )
        else:
            base = lines(next(a for a in d["cases"] if a["mesh"] == [z, *gw.MESH[0]]))
            drifts[f"{z}_{n}_{l}"] = {
                k: {q: max(abs(np.array(data[k][q]) - base[k][q])) for q in ("eV", "f")}
                for k in METHODS
            }
    metrics = {}
    for tag in METHODS:
        x = np.abs([t["error_eV"][tag] for t in table])
        y = np.abs([t["error_f"][tag] for t in table if t["error_f"]])
        metrics[tag] = dict(
            mae=x.mean(),
            maximum=x.max(),
            strength_mae=y.mean(),
            win=int(sum(x < np.abs([t["error_eV"]["tdhf"] for t in table]))),
            fwin=int(
                sum(y < np.abs([t["error_f"]["tdhf"] for t in table if t["error_f"]]))
            ),
        )
    return dict(table=table, metrics=metrics, drifts=drifts)


if __name__ == "__main__":
    result = scores()
    print(result["metrics"])
    for row in result["table"]:
        print(row["z"], row["shell"], *(round(a, 6) for a in row["error_eV"].values()))
    for method in METHODS:
        print(
            method,
            *(
                max(v[method][q] for v in result["drifts"].values())
                for q in ("eV", "f")
            ),
        )
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(result, allow_nan=False) + "\n")
