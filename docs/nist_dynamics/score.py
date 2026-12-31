"""Replay signed, no-shift L/M predictions and new common-final-state data."""

import argparse
import csv
import gzip
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV as EV
from docs.nist_dynamics import ba
from docs.nist_mixed import lm
from docs.nist_p0 import compare
from docs.non_xas import xes

ARCHIVE = ba.HERE / "channels.json.gz"
TABLE = ba.HERE / "ba.json"
UPPER = ("L1", "L2", "L3")
LOWER = ("M4", "M5", "N1", "N4", "N5")
OBS = "0f416066da8534a272496be952e7a459b0d590a30e4d920f34a543cce13aab80"
MODES = ba.MODES


def parse(folder):
    obs = {}
    for n, digest in lm.hold.SHA.items():
        path = folder / f"{n}.tsv"
        if xes.digest(path) != digest:
            raise ValueError("changed SRD 128 export")
        reader = csv.reader(path.read_text().splitlines()[4:], delimiter="\t")
        if next(reader)[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ]:
            raise ValueError("changed columns")
        lines = {}
        for r in reader:
            if len(r) < 3 or r[2] not in {a + b for a in UPPER for b in LOWER}:
                continue
            if len(r) != 13 or r[0] != n or r[1] or r[2] in lines:
                raise ValueError("invalid transition")
            if r[11] or not r[3] or not r[5]:
                continue
            lines[r[2]] = dict(
                theory=float(r[3]),
                theory_unc=float(r[4]),
                direct=float(r[5]),
                direct_unc=float(r[6]),
                ref=r[12],
            )
        obs[n] = dict(url=xes.URL.format(n), sha256=digest, lines=lines)
    return obs


def sources():
    return ba.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [Path(__file__).resolve(), ARCHIVE]
    }


def collect(folder):
    cases = {}
    for n in ba.base.run.NEW:
        cases[n] = {}
        for grid in ba.base.GRIDS:
            p = folder / f"{n}-{grid}"
            data = compare.read(p.with_suffix(".json"))
            if data.pop("sources") != ba.sources():
                raise ValueError("source drift")
            t = p.with_suffix(".time").read_text().split()
            cases[n][grid] = data | dict(
                external=list(map(float, t)),
                raw_sha256=xes.digest(p.with_suffix(".json")),
            )
    raw = json.dumps(cases, allow_nan=False, separators=(",", ":")).encode()
    ARCHIVE.write_bytes(gzip.compress(raw, mtime=0))


def reduce_channels(d, reference):
    if (
        d["spinor_sha256"] != reference["spinor_sha256"]
        or not max(d["projection"].values()) < 1e-7
        or not 0 < d["wall_s"] <= d["external"][0] + 0.005
        or not 0 < d["peak_KiB"] <= d["external"][3] < 3 * 1024**2
        or not all(0 < x < math.inf for x in d["external"])
    ):
        raise ValueError("state, projection or resource mismatch")
    expected = {}
    trace = 0.0
    for t in d["targets"]:
        m = len(t["pairs"])
        if not (
            0 <= t["hermitian"] < 1e-9
            and 0 <= t["residual"] < 1e-9
            and all(len(t[mode]) == m for mode in MODES)
        ):
            raise ValueError("invalid target")
        trace = max(trace, abs(math.fsum(t["diag"]) - math.fsum(t["full"])))
        for k in t["kappas"]:
            key = (t["hole"], t["j2"], k)
            if key in expected:
                raise ValueError("duplicate target")
            expected[key] = t
    if not trace < 1e-8 or set(d["blocks"]) != {str(k) for h, j, k in expected}:
        raise ValueError("missing angular block or trace drift")
    for b in d["blocks"].values():
        if not all(0 <= b[k] < 1e-7 for k in ("residual", "gram", "overlap")):
            raise ValueError("invalid radial block")
    sums = {mode: {h: [] for h in ba.LABELS} for mode in MODES}
    for row in d["rows"]:
        h = row["hole"]
        t = expected.pop((h, row["j2"], row["k"]))
        for mode in MODES:
            r = row[mode]
            if (
                r["roots"] != len(t["pairs"])
                or r["open"] != sum(v > 0 for v in t[mode])
                or not math.isclose(
                    r["norm"], row["free"]["norm"], abs_tol=1e-11, rel_tol=1e-11
                )
                or not (r["positive"][1] == r["total"][1] >= 0)
                or not np.isfinite([r["total"], r["positive"]]).all()
            ):
                raise ValueError("inconsistent ionic response")
            sums[mode][h].append(r)
    if expected:
        raise ValueError("incomplete spectrum")
    out = {}
    for mode, holes in sums.items():
        out[mode] = {}
        for h, rows in holes.items():
            pv, width, opened = [
                math.fsum(r[k][i] for r in rows) * EV
                for k, i in [("total", 0), ("total", 1), ("positive", 0)]
            ]
            out[mode][h] = dict(
                pv=pv, positive=opened, width=width, open=sum(r["open"] for r in rows)
            )
    return out


def levels(n, prior, kl, front):
    out = {}
    for h in UPPER:
        group = front[n] if h == "L1" else kl[n]
        df = group["h120"]["result"] if h == "L1" else group["h120"]
        neutral = group["v200"]["result"] if h == "L1" else group["v200"]
        term = neutral["partial"]["11"]["terms_Ha"][h]
        out[h] = (
            lm.ref.energy(df[h]) - term["closed"] - term["particle"] + term["scalar"]
        ) * EV - prior["open_eV"]["fine"][h]["pv"]
    if not abs(out["L2"] - out["L3"] - prior["atomx"]["L"]) < 1e-8:
        raise ValueError("L interval fails closure")
    return out


def predict(n, grids, parent, kl, front):
    prior = parent["report"]["predictions_eV"][n]
    ell = levels(n, prior, kl, front)
    all_grids = {}
    if grids.keys() != ba.base.GRIDS.keys():
        raise ValueError("missing radial grid")
    for g, d in grids.items():
        if d["name"] != n or d["grid"] != g:
            raise ValueError("wrong case")
        all_grids[g] = reduce_channels(d, parent["cases"][n][g])
    out = {}
    for mode in MODES:
        delta = {}
        width = {}
        for g, rows in all_grids.items():
            shifts = {}
            width[g] = {}
            for h in ba.LABELS:
                a, b = rows[mode][h], rows["free"][h]
                ref = prior["open_eV"][g][h]
                if (
                    not max(
                        abs(b["positive"] - ref["pv"]), abs(b["width"] - ref["width"])
                    )
                    < 1e-6
                ):
                    raise ValueError("open control failed")
                shifts[h] = a["pv"] - b["pv"]
                width[g][h] = a["width"]
            delta[g] = shifts
        shift = delta["fine"]
        pred = lm.observables(
            {k: prior["atomx"][k] + shift[k[2:]] - shift[k[:2]] for k in lm.LINES}
        )
        gates = {}
        for g, label in [("base", "surface"), ("neutral", "radial")]:
            changes = {h: delta[g][h] - shift[h] for h in ba.LABELS}
            dif = lm.observables(
                {
                    k: prior["changes_eV"][label][k] + changes[k[2:]] - changes[k[:2]]
                    for k in lm.LINES
                }
            )
            dw = {h: width[g][h] - width["fine"][h] for h in ba.LABELS}
            gates[label] = dict(lines=dif, width=dw, holes=changes)
        ok = prior["numerical_pass"] and all(
            abs(x) < 0.01
            for item in gates.values()
            for d in item.values()
            for x in d.values()
        )
        out[mode] = dict(
            lines=pred,
            L_levels={h: ell[h] - shift[h] for h in UPPER},
            shifts=shift,
            response=all_grids["fine"][mode],
            changes=gates,
            numerical_pass=ok,
        )
    return out


def intervals(obs, cases):
    data = []
    for n, d in obs.items():
        for end in LOWER:
            for a, b in combinations(UPPER, 2):
                lines = d["lines"]
                if a + end not in lines or b + end not in lines:
                    continue
                x, y = lines[a + end], lines[b + end]
                direct = x["direct"] - y["direct"]
                errors = {"NIST": x["theory"] - y["theory"] - direct}
                for mode, case in cases[n].items():
                    u = case["L_levels"]
                    errors[mode] = u[a] - u[b] - direct
                data.append(
                    dict(
                        element=n,
                        lines=[a + end, b + end],
                        direct=direct,
                        errors=errors,
                    )
                )
    scores = {}
    for mode in (*MODES, "NIST"):
        v = [abs(row["errors"][mode]) for row in data]
        scores[mode] = dict(count=len(v), mae_eV=math.fsum(v) / len(v), max_eV=max(v))
    return dict(scores=scores, rows=data)


def summarize(obs):
    if ba.prior.digest(obs) != OBS:
        raise ValueError("changed external observations")
    raw = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    if raw.keys() != ba.base.run.NEW.keys():
        raise ValueError("missing element")
    parent = compare.read(ba.REF)
    check = ba.prior.replay("ba", parent)
    front = compare.read(ba.prior.channel.PANEL)
    kl = compare.read(lm.ref.FROZEN)["cases"]
    pred = {n: predict(n, d, parent, kl, front["cases"]) for n, d in raw.items()}
    errors = {"NIST": check["errors_eV"]["NIST"]}
    for mode in MODES:
        errors[mode] = {
            n: lm.difference(
                d[mode]["lines"],
                {
                    k: v["direct_eV"]
                    for k, v in front["observations"][n]["lines"].items()
                },
            )
            for n, d in pred.items()
        }
    scores = {k: lm.metrics(d) for k, d in errors.items()}
    cost = math.fsum(d["external"][0] for g in raw.values() for d in g.values())
    return dict(
        cases_eV=pred,
        errors_eV=errors,
        scores=scores,
        extra_eV=intervals(obs, pred),
        numerical_pass=all(d["full"]["numerical_pass"] for d in pred.values()),
        beats_both=all(
            scores["full"][k] < min(scores["free"][k], scores["NIST"][k])
            for k in ("mae_eV", "max_eV", "split_mae_eV")
        ),
        worker_wall_sum_s=cost,
    )


def replay(data):
    if data["sources"] != sources():
        raise ValueError("source or archive drift")
    d = summarize(data["observations"])
    if d != data["report"]:
        raise ValueError("changed result")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--tables", type=Path)
    a = ap.parse_args()
    if a.folder:
        collect(a.folder)
        obs = parse(a.tables)
        TABLE.write_text(
            json.dumps(
                dict(sources=sources(), observations=obs, report=summarize(obs)),
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        )
    d = replay(compare.read(TABLE))
    print(
        d["scores"],
        d["extra_eV"]["scores"],
        d["numerical_pass"],
        d["worker_wall_sum_s"],
    )
