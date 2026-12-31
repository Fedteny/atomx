"""New L/M transitions and two independent energy cycles, in eV."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from atomx.constants import HARTREE_EV
from atomx.methods.hole_self_energy import Pole
from docs.nist_mixed import outer
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.nist_response import ref
from docs.non_xas import xes

HERE = outer.HERE
KM = ref.HERE / "ref.json"
LINES = ("L1M2", "L1M3", "L2M1", "L3M1")
CYCLES = {"M": ("L1M3", "L1M2", "KM3", "KM2"), "L": ("L2M1", "L3M1", "KL3", "KL2")}
OBS = "1cc543d4e1c9c93a5e3ef3883766ba32df044fb0333eecede6a4e2fa2fb39b3e"


def sources():
    return (
        outer.sources()
        | ref.sources()
        | {
            str(p.relative_to(xes.ROOT)): xes.digest(p)
            for p in [Path(__file__).resolve(), KM, Path(ref.__file__).resolve()]
        }
    )


def parse(folder):
    observations = {}
    for n, digest in hold.SHA.items():
        p = folder / f"{n}.tsv"
        if xes.digest(p) != digest:
            raise ValueError("changed SRD 128 export")
        raw = csv.reader(p.read_text().splitlines()[4:], delimiter="\t")
        if next(raw)[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ]:
            raise ValueError("unexpected columns")
        lines = {}
        for row in raw:
            if len(row) < 3 or row[2] not in LINES:
                continue
            if len(row) != 13 or row[0] != n or row[1] or row[2] in lines or row[11]:
                raise ValueError("ambiguous transition")
            lines[row[2]] = dict(
                theory_eV=float(row[3]),
                theory_unc_eV=float(row[4]),
                direct_eV=float(row[5]),
                direct_unc_eV=float(row[6]),
                blend=row[11],
                ref=row[12],
            )
        observations[n] = dict(url=xes.URL.format(n), sha256=digest, lines=lines)
    check(observations)
    return observations


def check(observations):
    if observations.keys() != run.NEW.keys():
        raise ValueError("incomplete LM panel")
    for n, d in observations.items():
        if (
            d["url"] != xes.URL.format(n)
            or d["sha256"] != hold.SHA[n]
            or set(d["lines"]) != set(LINES)
        ):
            raise ValueError("changed LM coverage")
    data = {n: d["lines"] for n, d in observations.items()}
    if (
        hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        != OBS
    ):
        raise ValueError("changed LM reference")


def collect(folder):
    cases = {}
    for n, inputs in run.NEW.items():
        case = cases[n] = {}
        for task in run.TASKS:
            path = folder / f"{n}-{task}"
            row = compare.read(path.with_suffix(".json"))
            if (row["name"], row["task"], row["inputs"], row["sources"]) != (
                n,
                task,
                list(inputs),
                outer.sources(),
            ):
                raise ValueError("input or source identity")
            wall, user, sys, rss = path.with_suffix(".time").read_text().split()
            case[task] = dict(
                wall_s=float(wall),
                user_s=float(user),
                system_s=float(sys),
                peak_KiB=int(rss),
                result=row["result"],
            )
    return cases


def vacancy(d, h, mass, shells, nucleus):
    hold.state(d, mass)
    occ = {s.label: s.occupation - int(s.label == outer.S[h]) for s in shells}
    if (
        d["occupation"] != occ
        or d["nucleus"] != nucleus
        or (d["J2"], d["parity"]) != (1, 1)
        or not 0 <= d["max_same_kappa_overlap"] <= 1e-7
        or d["orbital_Ha"].keys() != occ.keys()
        or not all(-math.inf < v < 0 for v in d["orbital_Ha"].values())
        or set(d["terms_Ha"]) != {"DF", "VP", "Breit"}
        or set(d["delta_Ha"]) != {"freq", "nms", "sms"}
        or not 0 < d["wk_Ha"] < -d["terms_Ha"]["VP"]
        or not abs(d["static_minus_dbsr_Ha"]) <= 1e-5
        or not abs(d["static_Ha"] - d["terms_Ha"]["Breit"] - d["static_minus_dbsr_Ha"])
        < 1e-12
        or not abs(d["zero_Ha"] - d["static_Ha"]) < 1e-8
        or not abs(d["finite_Ha"] - d["static_Ha"] - d["delta_Ha"]["freq"]) < 1e-12
        or set(d["csf_minus_trace_Ha"]) != {"static", "finite", "nms", "sms"}
        or not all(abs(v) < 1e-8 for v in d["csf_minus_trace_Ha"].values())
    ):
        raise ValueError(f"changed s vacancy {h}")
    return ref.energy(d)


def observables(line):
    if set(line) != set(LINES) or not all(math.isfinite(x) for x in line.values()):
        raise ValueError("invalid LM values")
    return line | {k: line[a] - line[b] for k, (a, b, _, _) in CYCLES.items()}


def difference(a, b):
    return observables({k: a[k] - b[k] for k in LINES})


def branches(values):
    return observables(
        {key: (values[key[:2]] - values[key[2:]]) * HARTREE_EV for key in LINES}
    )


def predict(n, case, kl, km):
    z, m, c = run.NEW[n]
    shells = run.kl.ke._parent(z, c)
    if case.keys() != run.TASKS.keys():
        raise ValueError("incomplete grid")
    bare = {}
    for task in ("h120", "h160"):
        s = case[task]["result"]
        if s.keys() != outer.S.keys():
            raise ValueError("missing s hole")
        energies = {h: vacancy(s[h], h, m, shells, kl[task]["K"]["nucleus"]) for h in s}
        energies.update({h: ref.energy(kl[task][h]) for h in ("L2", "L3")})
        energies.update({h: ref.energy(row) for h, row in km[task]["result"].items()})
        bare[task] = branches(energies)
    terms = {}
    for task in ("v160", "v200"):
        s = case[task]["result"]
        hold.state(s, m)
        if (
            s["occupation"] != {t.label: t.occupation for t in shells}
            or not 0 <= s["max_same_kappa_overlap"] <= 1e-7
            or any(
                s[k] != kl[task][k]
                for k in ("nucleus", "spinor_sha256", "update", "residual")
            )
            or set(s["partial"]) != set(map(str, run.TASKS[task][1]))
        ):
            raise ValueError("different neutral states")
        for l, d in s["partial"].items():
            base = kl[task]["partial"][l]
            if (
                d["counts"] != base["counts"]
                or d["gram"] != base["gram"]
                or not 0 <= d["gram"] < 1e-7
                or d["terms_Ha"].keys() != outer.S.keys()
                or not all(
                    p["channels"] > 0 and 0 < p["width"] < math.inf
                    for p in d["terms_Ha"].values()
                )
            ):
                raise ValueError("invalid virtual space or channel")
            rows = (
                d["terms_Ha"]
                | base["terms_Ha"]
                | km[task]["result"]["partial"][l]["terms_Ha"]
            )
            # Electron self energies enter a hole energy with the opposite sign.
            poles = {k: Pole(**p) for k, p in rows.items()}
            terms[task, l] = {
                t: branches({h: -getattr(p, t) for h, p in poles.items()})
                for t in ("particle", "closed", "scalar", "open_pv", "beyond_spherical")
            }
    main = terms["v200", "11"]
    inc = main["beyond_spherical"]
    predictions = observables({k: bare["h120"][k] + inc[k] for k in LINES})
    changes = dict(
        vacancy=difference(bare["h160"], bare["h120"]),
        radial=difference(terms["v160", "11"]["beyond_spherical"], inc),
        angular=difference(terms["v200", "10"]["beyond_spherical"], inc),
    )
    return dict(
        bare=bare["h120"],
        atomx=predictions,
        components_eV=main,
        changes_eV=changes,
        numerical_pass=all(
            abs(v) < 0.01 for row in changes.values() for v in row.values()
        ),
    )


def metrics(errors):
    def mean(keys):
        values = [abs(e[k]) for e in errors.values() for k in keys]
        return sum(values) / len(values)

    return dict(
        mae_eV=mean(LINES),
        max_eV=max(abs(e[k]) for e in errors.values() for k in LINES),
        split_mae_eV=mean(CYCLES),
        L1M23_mae_eV=mean(LINES[:2]),
        L23M1_mae_eV=mean(LINES[2:]),
        M_interval_mae_eV=mean(["M"]),
        L_interval_mae_eV=mean(["L"]),
    )


def summarize(cases, observations):
    check(observations)
    if cases.keys() != run.NEW.keys():
        raise ValueError("missing LM element")
    kl, km = compare.read(ref.FROZEN), compare.read(KM)
    alpha = hold.replay(kl)["predictions"]
    beta = ref.replay(km)["predicted_eV"]
    kl_ref = compare.read(ref.KL)
    predictions, cycles = {}, {}
    errors = {k: {} for k in ("atomx", "bare", "NIST")}
    for n in run.NEW:
        case = cases[n]
        if not all(
            0 < row[k] < math.inf
            for row in case.values()
            for k in ("wall_s", "user_s", "system_s", "peak_KiB")
        ):
            raise ValueError("invalid task timing")
        p = predictions[n] = predict(n, case, kl["cases"][n], km["cases"][n])
        rows = observations[n]["lines"]
        direct = {k: v["direct_eV"] for k, v in rows.items()}
        theory = {k: v["theory_eV"] for k, v in rows.items()}
        for name in errors:
            errors[name][n] = difference(theory if name == "NIST" else p[name], direct)
        all_lines = rows | kl_ref[n]["lines"] | km["refs"][n]["lines"]
        cycles[n] = {}
        for k, (a, b, c, d) in CYCLES.items():

            def loop(key, all_lines=all_lines, a=a, b=b, c=c, d=d):
                return (all_lines[a][key] - all_lines[b][key]) - (
                    all_lines[c][key] - all_lines[d][key]
                )

            measured = loop("direct_eV")
            bound = sum(all_lines[i]["direct_unc_eV"] for i in (a, b, c, d))
            calc = (
                p["atomx"][k]
                - (beta[n]["atomx"] if k == "M" else alpha[n]["unclipped"])["splitting"]
            )
            if not abs(calc) < 2e-8:
                raise ArithmeticError("inconsistent shared-hole cycle")
            cycles[n][k] = dict(
                direct=measured,
                uncertainty_sum=bound,
                compatible=abs(measured) <= bound,
                theory=loop("theory_eV"),
                atomx=calc,
            )
    scores = {m: metrics(e) for m, e in errors.items()}
    passed = all(p["numerical_pass"] for p in predictions.values())
    return dict(
        predicted_eV=predictions,
        errors_eV=errors,
        cycles_eV=cycles,
        scores=scores,
        numerical_pass=passed,
        beats_NIST=passed
        and all(scores["atomx"][k] < scores["NIST"][k] for k in compare.old.GATES),
    )


def replay(data):
    if data["sources"] != sources():
        raise ValueError("changed source")
    result = summarize(data["cases"], data["observations"])
    if result != data["report"]:
        raise ValueError("changed comparison")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tsv", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--output", type=Path, default=HERE / "lm.json")
    a = ap.parse_args()
    if a.raw or a.tsv:
        if not (a.raw and a.tsv):
            ap.error("require both --raw and --tsv")
        data = dict(cases=collect(a.raw), observations=parse(a.tsv), sources=sources())
        data["report"] = summarize(data["cases"], data["observations"])
        hold.save(a.output, data)
    result = replay(compare.read(a.output))
    print(result["scores"], result["numerical_pass"], result["beats_NIST"])
