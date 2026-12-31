"""Rebuild LM predictions from matched DF energies and open-channel residues."""

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations_with_replacement
from pathlib import Path

from atomx.constants import HARTREE_EV as EV
from docs.nist_continuum import ba, new
from docs.nist_mixed import channel, lm
from docs.nist_p0 import compare
from docs.non_xas import xes

OBS = "7d81932732f07cea0cbebcdca68ec8b28c3cbbe834c6ae36e9a5ba03b73d14b5"
NIST = xes.HERE / "nist.json"
PANELS = {"ba": (ba.run.NEW, ba.GRIDS, ba), "new": (new.PANEL, new.TASKS, new)}


def digest(d):
    return hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def parse(folder):
    out = {}
    for n, keys in new.PANEL.items():
        path = folder / f"{n}.tsv"
        raw = csv.reader(path.read_text().splitlines()[4:], delimiter="\t")
        if next(raw)[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ]:
            raise ValueError("changed NIST columns")
        cross = ["KM3", "KM2"] if n == "Kr" else ["KL3", "KL2"]
        lines = {}
        for r in raw:
            if len(r) < 3 or r[2] not in (*keys, *cross):
                continue
            if (
                len(r) != 13
                or r[0] != n
                or r[1]
                or r[11]
                or not r[12]
                or (r[2] in keys and r[12] != "1d")
                or r[2] in lines
            ):
                raise ValueError("ambiguous observation")
            lines[r[2]] = dict(
                theory_eV=float(r[3]),
                theory_unc_eV=float(r[4]),
                direct_eV=float(r[5]),
                direct_unc_eV=float(r[6]),
                ref=r[12],
            )
        if (
            set(lines) != {*keys, *cross}
            or xes.digest(path) != compare.read(NIST)[n]["sha256"]
        ):
            raise ValueError("changed NIST export")
        out[n] = dict(
            url=xes.URL.format(n),
            sha256=xes.digest(path),
            lines={k: lines[k] for k in keys},
            cross={k: lines[k] for k in cross},
        )
    return out


def sources(panel):
    return PANELS[panel][2].sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (Path(__file__).resolve(), NIST)
    }


def collect(folder, panel):
    names, jobs, module = PANELS[panel]
    signature = module.sources()
    cases = {}
    for n in names:
        cases[n] = {}
        for j in jobs:
            path = folder / f"{n}-{j}"
            d = compare.read(path.with_suffix(".json"))
            if (
                d.pop("sources") != signature
                or d["name"] != n
                or d.get("task", d.get("grid")) != j
            ):
                raise ValueError("unexpected task or source")
            wall, user, system, rss = path.with_suffix(".time").read_text().split()
            d["external"] = dict(
                wall_s=float(wall),
                user_s=float(user),
                system_s=float(system),
                peak_KiB=int(rss),
            )
            cases[n][j] = d
    return cases


def reduce_channels(d, g, eps, kappas, keys):
    params = ba.GRIDS[g]
    ns = 11 + 105 + math.ceil((params[1] - 1.05) / params[2]) + 32 - 1
    if (
        d["params"] != list(params)
        or d["ns"] != ns
        or set(d["rows"]) != set(keys)
        or eps.keys() != kappas.keys()
        or not all(-math.inf < e < 0 for e in eps.values())
        or set(d["projection"]) != {"gram", "projection_L2", "surface"}
        or not all(0 <= v < 1e-7 for v in d["projection"].values())
    ):
        raise ValueError("invalid projection or grid")
    blocks = d["blocks"]
    for k, block in blocks.items():
        occ = list(kappas.values()).count(int(k))
        if (
            block["occupied"] != occ
            or block["roots"] != 2 * ns - 3 - occ
            or not 0 <= block["overlap"] < 1e-8
            or not 0 <= block["gram"] < 1e-7
            or not 0 <= block["residual"] < 1e-9
        ):
            raise ValueError("invalid S complement")
    result = {}
    seen = set()
    allowed = ba.cp.mbpt._allowed_k_range
    expected = set()
    for h, rows in d["rows"].items():
        if not rows:
            raise ValueError("unmatched channels")
        a = ba.LABELS[h]
        # Enumerate independently of the magnitude of any radial integral.
        th = 2 * abs(kappas[a]) - 1
        for i, j in combinations_with_replacement(sorted(kappas), 2):
            if eps[i] + eps[j] <= eps[a]:
                continue
            tb = 2 * abs(kappas[i]) - 1
            for k in range(-12, 12):
                if k == 0:
                    continue
                tr = 2 * abs(k) - 1
                if i == j and not any(
                    abs(th - tr) <= x <= th + tr for x in range(0, 2 * tb + 1, 4)
                ):
                    continue
                if any(
                    set(allowed(kappas[b], kappas[a])) & set(allowed(kappas[c], k))
                    for b, c in ((i, j), (j, i))
                ):
                    expected.add((h, i, j, k))
        for i, j, k, p, w, sea in rows:
            key = (h, *sorted([i, j]), k)
            if (
                key in seen
                or key not in expected
                or not all(map(math.isfinite, (p, w, sea)))
                or w < 0
                or sea > 0
            ):
                raise ValueError("invalid open channel")
            seen.add(key)
        result[h] = dict(
            zip(
                ("pv", "width", "sea"),
                [math.fsum(x) * EV for x in list(zip(*rows, strict=True))[3:]],
                strict=True,
            )
        )
    if seen != expected or {str(k[-1]) for k in seen} != blocks.keys():
        raise ValueError("mismatched partial waves")
    return result, seen


def control(d, eps):
    c = d["control"]
    h, i, j, k = ba.CHECK
    t = eps[i] + eps[j] - eps[ba.LABELS[h]]
    (row,) = [r for r in d["rows"][h] if r[:3] == [i, j, k]]
    if (
        c["threshold_Ha"] != t
        or set(c["pv_Ha"]) != {"16/32", "16/64", "32/32", "32/64"}
        or not all(0 <= c[v] < 1e-8 for v in ("matching", "residual", "overlap"))
        or not 0 <= c["tail_bound_Ha"] * EV < 1e-3
    ):
        raise ValueError("invalid matched continuum")
    err = max(abs(x - row[3]) for x in c["pv_Ha"].values()) * EV
    dw = abs(c["width_Ha"] - row[4]) * EV
    if not (err < 1e-3 and dw < 1e-3):
        raise ValueError("dispersion or normalization failed")
    return dict(
        t_eV=t * EV,
        pv_eV=row[3] * EV,
        width_eV=row[4] * EV,
        max_pv_error_eV=err,
        width_error_eV=dw,
    )


def observables(n, branches):
    if n in new.PANEL:
        a, b = new.PANEL[n]
        return branches | {"interval": branches[a] - branches[b]}
    return lm.observables(branches)


def prediction(n, bare, terms, rows, delta):
    keys = new.PANEL.get(n, lm.LINES)

    def line(label, l):
        levels = {}
        for h, d in terms[ba.GRIDS[label][0], l].items():
            levels[h] = (d["closed"] + d["particle"] - d["scalar"]) * EV + rows[label][
                h
            ]["pv"]
        return {k: bare[k] + levels[k[2:]] - levels[k[:2]] for k in keys}

    main = line("fine", "11")
    changes = {"vacancy": observables(n, {k: delta[k] for k in keys})}
    for label, g, l in (
        ("angular", "fine", "10"),
        ("radial", "neutral", "11"),
        ("surface", "base", "11"),
    ):
        alt = line(g, l)
        changes[label] = observables(n, {k: alt[k] - main[k] for k in keys})
    width = {
        g: {h: rows[g][h]["width"] - x["width"] for h, x in rows["fine"].items()}
        for g in ("base", "neutral")
    }
    ok = all(
        abs(x) < 0.01 for d in [*changes.values(), *width.values()] for x in d.values()
    )
    return dict(
        atomx=observables(n, main),
        bare=observables(n, {k: bare[k] for k in keys}),
        changes_eV=changes,
        width_changes_eV=width,
        open_eV=rows,
        numerical_pass=ok,
    )


def existing(cases):
    parent = compare.read(channel.PANEL)
    prior = lm.replay(parent)
    kl = compare.read(lm.ref.FROZEN)["cases"]
    km = compare.read(lm.KM)["cases"]
    checks = {}
    predictions = {}
    for n, case in cases.items():
        z, _, cfg = ba.run.NEW[n]
        kappas = {s.label: s.kappa for s in ba.run.kl.ke._parent(z, cfg)}
        terms = {}
        rows = {}
        seen = None
        for g, d in case.items():
            ns = ba.GRIDS[g][0]
            task = f"v{ns}"
            ref = kl[n][task]
            if d["spinor_sha256"] != ref["spinor_sha256"]:
                raise ValueError("changed neutral")
            for l in ref["partial"]:
                bank = {}
                for part in (
                    ref,
                    km[n][task]["result"],
                    parent["cases"][n][task]["result"],
                ):
                    bank.update(part["partial"][l]["terms_Ha"])
                terms[ns, l] = {h: bank[h] for h in ba.LABELS}
            rows[g], ids = reduce_channels(d, g, ref["eps_Ha"], kappas, ba.LABELS)
            if seen is not None and ids != seen:
                raise ValueError("open channels changed across meshes")
            seen = ids
            if n == "Ba":
                checks[g] = control(d, ref["eps_Ha"])
            elif d["control"] is not None:
                raise ValueError("unexpected control")
        p = prior["predicted_eV"][n]
        prediction_n = prediction(n, p["bare"], terms, rows, p["changes_eV"]["vacancy"])
        predictions[n] = prediction_n | dict(box=p["atomx"])
    return predictions, parent["observations"], checks


def unseen(n, case):
    z, m, cfg = xes.PANEL[n]
    shells = ba.run.kl.ke._parent(z, cfg)
    kappas = {s.label: s.kappa for s in shells}
    keys = new.holes(n)
    nuc = case["v200"]["result"]["nucleus"]

    def verify(d, h=None):
        lm.hold.state(d, m)
        if (
            not 0 <= d["overlap"] < 1e-7
            or not 0 < d["iterations"] <= 160
            or d["nucleus"] != nuc
            or d["occupation"]
            != {
                s.label: s.occupation - int(s.label == ba.LABELS.get(h)) for s in shells
            }
        ):
            raise ValueError("different occupation or nucleus")
        if h is not None:
            k = kappas[ba.LABELS[h]]
            if (
                (d["J2"], d["parity"]) != (2 * abs(k) - 1, 1 if k == -1 else -1)
                or set(d["terms_Ha"]) != {"DF", "Breit", "VP"}
                or set(d["delta_Ha"]) != {"freq", "nms", "sms"}
                or not 0 < d["wk_Ha"] < -d["terms_Ha"]["VP"]
                or not abs(d["static_minus_dbsr_Ha"]) <= 1e-5
                or not abs(
                    d["static_Ha"] - d["terms_Ha"]["Breit"] - d["static_minus_dbsr_Ha"]
                )
                < 1e-12
                or not abs(d["zero_Ha"] - d["static_Ha"]) < 1e-8
                or not abs(d["finite_Ha"] - d["static_Ha"] - d["delta_Ha"]["freq"])
                < 1e-12
                or set(d["csf_minus_trace_Ha"]) != {"static", "finite", "nms", "sms"}
                or not all(abs(x) < 1e-8 for x in d["csf_minus_trace_Ha"].values())
            ):
                raise ValueError("wrong vacancy sector or corrections")
            return lm.ref.energy(d)

    bare = {}
    terms = {}
    rows = {}
    seen = None
    for job, data in case.items():
        ns, angular = ba.run.TASKS[job]
        d = data["result"]
        if data["inputs"] != list(xes.PANEL[n]):
            raise ValueError("changed input")
        if not angular:
            if set(d) != set(keys):
                raise ValueError("missing vacancy")
            e = {h: verify(d[h], h) for h in keys}
            bare[ns] = {k: (e[k[:2]] - e[k[2:]]) * EV for k in new.PANEL[n]}
            continue
        verify(d)
        if set(d["partial"]) != set(map(str, angular)) or set(d["open"]) != {
            g for g, v in ba.GRIDS.items() if v[0] == ns
        }:
            raise ValueError("incomplete grids")
        for l, v in d["partial"].items():
            expected = {
                str(k): ns - 3 - int(k > 0) - list(kappas.values()).count(k)
                for k in range(-int(l) - 1, int(l) + 1)
                if k
            }
            t = terms[ns, l] = v["terms_Ha"]
            if (
                v["counts"] != expected
                or not 0 <= v["gram"] < 1e-7
                or set(t) != set(keys)
                or any(
                    set(b) != {"closed", "particle", "scalar"} or not b["particle"] < 0
                    for b in t.values()
                )
            ):
                raise ValueError("changed virtual space")
        for g, r in d["open"].items():
            rows[g], ids = reduce_channels(r, g, d["eps_Ha"], kappas, keys)
            if seen is not None and ids != seen:
                raise ValueError("changed channels")
            seen = ids
    return prediction(
        n, bare[120], terms, rows, {k: bare[160][k] - v for k, v in bare[120].items()}
    )


def metrics(errors):
    values = [abs(x) for d in errors.values() for k, x in d.items() if k != "interval"]
    return dict(
        mae_eV=sum(values) / len(values),
        max_eV=max(values),
        split_mae_eV=sum(abs(d["interval"]) for d in errors.values()) / len(errors),
    )


def summarize(panel, cases, obs):
    names, jobs, _ = PANELS[panel]
    if names.keys() != cases.keys():
        raise ValueError("incomplete panel")
    cost = 0.0
    for n, case in cases.items():
        if set(case) != set(jobs):
            raise ValueError("incomplete grid")
        for j, d in case.items():
            t = d["external"]
            if (
                d["name"] != n
                or d.get("task", d.get("grid")) != j
                or not 0 < d["elapsed_s"] <= t["wall_s"] + 0.005
                or not 0 < d["peak_KiB"] <= t["peak_KiB"]
                or not all(0 < x < math.inf for x in t.values())
            ):
                raise ValueError("invalid task")
            cost += t["wall_s"]
    if panel == "ba":
        pred, refs, checks = existing(cases)
        if obs is not None:
            raise ValueError("Ba uses the frozen table")
    else:
        if digest(obs) != OBS:
            raise ValueError("changed new references")
        pred = {n: unseen(n, cases[n]) for n in names}
        refs = obs
        checks = {}
        for n, table in refs.items():
            x, y = (table["lines"][k] for k in new.PANEL[n])
            a, b = (
                table["cross"][k]
                for k in (("KM3", "KM2") if n == "Kr" else ("KL3", "KL2"))
            )
            split = a["direct_eV"] - b["direct_eV"]
            checks[n] = dict(
                cross_eV=split,
                direct_eV=x["direct_eV"] - y["direct_eV"],
                uncertainty_sum_eV=sum(r["direct_unc_eV"] for r in (a, b, x, y)),
                atomx_minus_cross_eV=pred[n]["atomx"]["interval"] - split,
            )
    errors = {}
    for n, p in pred.items():
        lines = refs[n]["lines"]
        for mode in ("atomx", "bare", "NIST", *(["box"] if panel == "ba" else [])):
            errors.setdefault(mode, {})[n] = observables(
                n,
                {
                    k: (v["theory_eV"] if mode == "NIST" else p[mode][k])
                    - v["direct_eV"]
                    for k, v in lines.items()
                },
            )
    scores = {
        k: (lm.metrics if panel == "ba" else metrics)(v) for k, v in errors.items()
    }
    passed = all(d["numerical_pass"] for d in pred.values())
    wins = {
        x: all(
            scores["atomx"][k] < scores[x][k]
            for k in ("mae_eV", "max_eV", "split_mae_eV")
        )
        for x in scores
        if x != "atomx"
    }
    return dict(
        predictions_eV=pred,
        controls=checks,
        errors_eV=errors,
        scores=scores,
        numerical_pass=passed,
        beats=wins,
        worker_wall_sum_s=cost,
    )


def replay(panel, data):
    if (
        data["sources"] != sources(panel)
        or digest(data["cases"]) != data["cases_sha256"]
    ):
        raise ValueError("stale run or damaged cases")
    report = summarize(panel, data["cases"], data["observations"])
    if report != data["report"]:
        raise ValueError("changed report")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", choices=PANELS)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--tables", type=Path)
    a = ap.parse_args()
    path = ba.HERE / f"{a.panel}.json"
    if a.folder:
        obs = parse(a.tables) if a.panel == "new" else None
        cases = collect(a.folder, a.panel)
        data = dict(
            sources=sources(a.panel),
            cases=cases,
            cases_sha256=digest(cases),
            observations=obs,
            report=summarize(a.panel, cases, obs),
        )
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    d = replay(a.panel, compare.read(path))
    print(d["scores"], d["numerical_pass"], d["worker_wall_sum_s"])
