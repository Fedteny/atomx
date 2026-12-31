"""Reconstruct the Ba continuum diagnosis without selecting a grid from experiment."""

import argparse
import math
from pathlib import Path

from atomx.constants import HARTREE_EV
from atomx.methods.hole_self_energy import Pole
from docs.nist_mixed import balance, lm, pv, refine
from docs.nist_p0 import compare
from docs.non_xas import xes

PANEL = lm.HERE / "lm.json"
GRIDS = {
    "pv": (pv, (160, 200)),
    "full": (refine, (260, 320)),
    "kb": (balance, (160, 200, 260)),
}


def sources():
    return (
        lm.sources()
        | balance.sources()
        | {
            str(p.relative_to(xes.ROOT)): xes.digest(p)
            for p in [PANEL, Path(__file__).resolve()]
        }
    )


def collect(folder):
    rows = {}
    for prefix, (module, grids) in GRIDS.items():
        for ns in grids:
            tag = f"{prefix}{ns}"
            row = compare.read(folder / f"{tag}.json")
            if row.pop("sources") != module.sources():
                raise ValueError("source drift")
            rows[tag] = row
    return dict(rows=rows, sources=sources())


def channels(d, neutral, partial):
    if (d["spinor_sha256"], d["gram"]) != (neutral["spinor_sha256"], partial["gram"]):
        raise ValueError("wrong occupied or virtual basis")
    pole = partial["terms_Ha"]["M1"]
    values = {}
    for key, r in d["rows"].items():
        b, c, k = key.split()
        eps = neutral["eps_Ha"]
        target = (eps[b] + eps[c] - eps["3s1/2"]) * HARTREE_EV
        x, w = r["neighbors_eV"], r["weights_eV2"]
        if (
            k not in partial["counts"]
            or not target > 0
            or not abs(r["threshold_eV"] - target) < 1e-8
            or not (len(x) == len(w) == 8 and x[3] < target <= x[4])
            or not all(a < b for a, b in zip(x, x[1:], strict=False))
            or not all(0 <= a < math.inf for a in w)
            or not 0 <= r["width_eV"] < math.inf
        ):
            raise ValueError("invalid channel")
        values[key] = r["pv_eV"] + r["bound_eV"]
    if (
        len(values) != pole["channels"]
        or not abs(math.fsum(values.values()) - pole["open_pv"] * HARTREE_EV) < 1e-9
        or not abs(
            math.fsum(v["width_eV"] for v in d["rows"].values())
            - pole["width"] * HARTREE_EV
        )
        < 1e-9
    ):
        raise ValueError("channel sum failed")
    return values


def observables(terms, bare, direct):
    if {k: v["channels"] for k, v in terms.items()} != {
        "L2": 327,
        "L3": 399,
        "M1": 209,
    }:
        raise ValueError("missing channels")
    poles = {h: Pole(**v) for h, v in terms.items()}
    if not all(
        0 < p.width < math.inf and math.isfinite(p.beyond_spherical)
        for p in poles.values()
    ):
        raise ValueError("invalid pole")
    m = poles["M1"]
    lines = {
        h + "M1": bare[h + "M1"]
        + (m.beyond_spherical - poles[h].beyond_spherical) * HARTREE_EV
        for h in ("L2", "L3")
    }
    lines["L"] = lines["L2M1"] - lines["L3M1"]
    return dict(
        lines_eV=lines,
        error_eV={k: v - direct[k] for k, v in lines.items()},
        open_eV=m.open_pv * HARTREE_EV,
        width_eV=m.width * HARTREE_EV,
    )


def summarize(data):
    rows = data["rows"]
    expected = {f"{k}{n}": n for k, (_, grids) in GRIDS.items() for n in grids}
    if data["sources"] != sources() or rows.keys() != expected.keys():
        raise ValueError("changed diagnosis")
    original = compare.read(PANEL)
    bare = lm.replay(original)["predicted_eV"]["Ba"]["bare"]
    direct = lm.observables(
        {k: v["direct_eV"] for k, v in original["observations"]["Ba"]["lines"].items()}
    )
    base = compare.read(lm.ref.FROZEN)["cases"]["Ba"]
    ref = base["v200"]
    full, kb, ledger = {}, {}, {}
    agreement = {}
    for tag, ns in expected.items():
        d = rows[tag]
        if (
            d["ns"] != ns
            or not 0 < d["wall_s"] < math.inf
            or not 0 < d["peak_KiB"] < math.inf
        ):
            raise ValueError("wrong grid or cost")
        if tag.startswith("pv"):
            q = "v" + str(ns)
            partial = original["cases"]["Ba"][q]["result"]["partial"]["11"]
            ledger[ns] = channels(d, base[q], partial)
            terms = base[q]["partial"]["11"]["terms_Ha"] | partial["terms_Ha"]
            full[str(ns)] = observables(
                {h: terms[h] for h in refine.LABELS}, bare, direct
            )
            continue
        lm.hold.state(d, 138)
        unequal = tag.startswith("kb")
        counts = {
            k: v + ns - 200 - int(unequal and int(k) < 0)
            for k, v in ref["partial"]["11"]["counts"].items()
        }
        if (
            d["counts"] != counts
            or not 0 <= d["gram"] < 1e-7
            or d["nucleus"] != ref["nucleus"]
        ):
            raise ValueError("basis drift")
        if unequal:
            if d["eps_Ha"].keys() != ref["eps_Ha"].keys():
                raise ValueError("different shells")
            eps = d["eps_Ha"]
            threshold = eps["3p3/2"] + eps["4p1/2"] - eps["3s1/2"]
            if set(d["near"]) != {"2", "-1", "-3"}:
                raise ValueError("wrong diagnostic partial waves")
            for wave in d["near"].values():
                x = wave["neighbors_Ha"]
                if (
                    not abs(wave["threshold_Ha"] - threshold) < 1e-12
                    or len(x) != 8
                    or not x[3] < threshold <= x[4]
                    or not all(a < b for a, b in zip(x, x[1:], strict=False))
                ):
                    raise ValueError("incorrect energy ladder around threshold")
            agreement[tag] = max(
                abs(d["energy_Ha"] - ref["energy_Ha"]),
                *(abs(v - ref["eps_Ha"][k]) for k, v in d["eps_Ha"].items()),
            )
            if not agreement[tag] < 1e-6:
                raise ValueError("occupied energy disagreement")
        (kb if unequal else full)[str(ns)] = observables(d["terms_Ha"], bare, direct)
    if ledger[160].keys() != ledger[200].keys():
        raise ValueError("different individual channels")
    delta = {k: v - ledger[200][k] for k, v in ledger[160].items()}
    key = max(delta, key=lambda k: abs(delta[k]))
    total = math.fsum(delta.values())

    def changes(series):
        steps = {}
        for a, b in zip(series, list(series)[1:], strict=False):
            diffs = {
                k: v - series[a]["lines_eV"][k]
                for k, v in series[b]["lines_eV"].items()
            }
            steps[f"{a}-{b}"] = dict(
                delta_eV=diffs, passed=all(abs(v) < 0.01 for v in diffs.values())
            )
        return steps

    return dict(
        key=key,
        channel_eV=delta[key],
        total_eV=total,
        fraction=delta[key] / total if total else None,
        equal=full,
        unequal=kb,
        equal_steps=changes(full),
        unequal_steps=changes(kb),
        max_occupied_delta_Ha=agreement,
        task_sum_s=sum(d["wall_s"] for d in rows.values()),
        peak_KiB=max(d["peak_KiB"] for d in rows.values()),
    )


def replay(data):
    result = summarize(data)
    if data["report"] != result:
        raise ValueError("changed archived channel diagnosis")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, default=lm.HERE / "pv.json")
    args = parser.parse_args()
    if args.raw:
        data = collect(args.raw)
        data["report"] = summarize(data)
        lm.hold.save(args.output, data)
    print(replay(compare.read(args.output)))
