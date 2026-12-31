"""Fixed KM2/3 comparison and common-hole cancellation with the prior KL result."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from atomx.constants import HARTREE_EV
from atomx.methods.hole_self_energy import Pole
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.nist_response import km
from docs.non_xas import xes

LINES = ("KM2", "KM3")
HERE = km.HERE
FROZEN = hold.HERE / "hold.json"
KL = hold.HERE / "nist.json"


def sources():
    return km.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [Path(__file__).resolve(), FROZEN, KL, Path(hold.__file__).resolve()]
    }


def tables(directory):
    refs = {}
    for n in run.NEW:
        f = directory / f"{n}.tsv"
        if xes.digest(f) != hold.SHA[n]:
            raise ValueError("changed SRD 128 file")
        rows = csv.reader(f.read_text().splitlines()[4:], delimiter="\t")
        header = next(rows)
        if header[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ]:
            raise ValueError("unrecognized data columns")
        lines = {}
        for row in rows:
            if len(row) < 3 or row[2] not in LINES:
                continue
            if len(row) != 13 or row[2] in lines or row[0] != n or row[1]:
                raise ValueError("ambiguous KM transition")
            lines[row[2]] = dict(
                theory_eV=float(row[3]),
                theory_unc_eV=float(row[4]),
                direct_eV=float(row[5]),
                direct_unc_eV=float(row[6]),
                blend=row[11],
                ref=row[12],
            )
        refs[n] = dict(url=xes.URL.format(n), sha256=xes.digest(f), lines=lines)
    validate_refs(refs)
    return refs


def validate_refs(refs):
    if refs.keys() != run.NEW.keys():
        raise ValueError("incomplete KM panel")
    for n, item in refs.items():
        if (
            item["url"] != xes.URL.format(n)
            or item["sha256"] != hold.SHA[n]
            or set(item["lines"]) != set(LINES)
        ):
            raise ValueError("KM reference mismatch")
        for r in item["lines"].values():
            if (
                r["blend"]
                or not r["ref"]
                or not all(
                    0 < r[k] < math.inf
                    for k in (
                        "theory_eV",
                        "direct_eV",
                        "direct_unc_eV",
                        "theory_unc_eV",
                    )
                )
            ):
                raise ValueError("incomplete or blended KM line")

    # Bind also the publication codes and uncertainty fields not used
    # in the error scores to the verified SRD 128 export.
    payload = json.dumps(refs, sort_keys=True, separators=(",", ":")).encode()
    expected = "58f22e525fe6ef6748e2cbbeb37cbc32b104421642582590c0fe3ddc968bdd27"
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("changed SRD 128 extract")


def collect(directory):
    cases = {}
    for name, inputs in run.NEW.items():
        case = cases[name] = {}
        for task in run.TASKS:
            path = directory / f"{name}-{task}"
            row = compare.read(path.with_suffix(".json"))
            if (row["name"], row["inputs"], row["task"], row["sources"]) != (
                name,
                list(inputs),
                task,
                km.sources(),
            ):
                raise ValueError(f"inconsistent input identity {path}")
            wall, user, sys, rss = path.with_suffix(".time").read_text().split()
            case[task] = dict(
                result=row["result"],
                wall_s=float(wall),
                user_s=float(user),
                system_s=float(sys),
                peak_KiB=int(rss),
            )
    return cases


def pair(values):
    a, b = values
    if not all(map(math.isfinite, (a, b))):
        raise ValueError("nonfinite energy")
    return dict(KM2=a, KM3=b, centroid=(a + 2 * b) / 3, splitting=b - a)


def delta(a, b, scale=-1):
    return pair(a[k] + scale * b[k] for k in LINES)


def energy(d):
    return (
        sum(d["terms_Ha"].values())
        + d["shabaev_Ha"]
        + d["wk_Ha"]
        + sum(d["delta_Ha"].values())
    )


def predict(name, record, base):
    z, m, c = run.NEW[name]
    if record.keys() != run.TASKS.keys():
        raise ValueError("incomplete convergence check")
    shells = run.kl.ke._parent(z, c)
    bare = {}
    for t in ("h120", "h160"):
        K = base[t]["K"]
        rows = record[t]["result"]
        if rows.keys() != km.M.keys():
            raise ValueError("missing M vacancy")
        for h, d in rows.items():
            hold.state(d, m)
            occ = {s.label: s.occupation - int(s.label == km.M[h]) for s in shells}
            if (
                d["nucleus"] != K["nucleus"]
                or occ != d["occupation"]
                or d["orbital_Ha"].keys() != occ.keys()
                or (d["J2"], d["parity"]) != (int(h[1]) * 2 - 3, -1)
                or not all(-math.inf < e < 0 for e in d["orbital_Ha"].values())
                or not 0 <= d["max_same_kappa_overlap"] <= 1e-7
                or set(d["terms_Ha"]) != {"DF", "Breit", "VP"}
                or not 0 < d["wk_Ha"] < -d["terms_Ha"]["VP"]
                or set(d["delta_Ha"]) != {"freq", "nms", "sms"}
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
                raise ValueError(f"{name} {t} {h} vacancy drift")
        bare[t] = pair((energy(K) - energy(rows[h])) * HARTREE_EV for h in km.M)
    shifts = {}
    for t in ("v160", "v200"):
        row = record[t]["result"]
        hold.state(row, m)
        ns, limits = run.TASKS[t]
        if (
            row["occupation"] != {s.label: s.occupation for s in shells}
            or any(
                row[k] != base[t][k]
                for k in ("spinor_sha256", "residual", "update", "nucleus")
            )
            or set(row["partial"]) != set(map(str, limits))
        ):
            raise ValueError("K/M reference mismatch")
        for l in limits:
            d = row["partial"][str(l)]
            other = base[t]["partial"][str(l)]
            if (
                d["counts"] != other["counts"]
                or d["gram"] != other["gram"]
                or d["terms_Ha"].keys() != km.M.keys()
                or not all(
                    0 <= p["width"] < math.inf and p["channels"] > 0
                    for p in d["terms_Ha"].values()
                )
            ):
                raise ValueError("changed virtual basis or invalid partial wave")
            k = Pole(**other["terms_Ha"]["K"]).beyond_spherical
            shifts[t, l] = pair(
                (Pole(**d["terms_Ha"][h]).beyond_spherical - k) * HARTREE_EV
                for h in km.M
            )
    main = shifts["v200", 11]
    changes = dict(
        hole=delta(bare["h160"], bare["h120"]),
        neutral=delta(shifts["v160", 11], main),
        angular=delta(shifts["v200", 10], main),
    )
    return dict(
        bare=bare["h120"],
        increment=main,
        atomx=delta(bare["h120"], main, 1),
        changes=changes,
        numerical_pass=all(abs(x) < 0.01 for d in changes.values() for x in d.values()),
    )


def metrics(err):
    return compare.old.score(
        {n: compare.old.doublet(v["KM2"], v["KM3"]) for n, v in err.items()}
    )


def summarize(cases, refs):
    frozen = compare.read(FROZEN)
    kl = hold.replay(frozen)
    if cases.keys() != run.NEW.keys():
        raise ValueError("missing predicted elements")
    preds = {n: predict(n, cases[n], frozen["cases"][n]) for n in run.NEW}
    validate_refs(refs)
    kl_refs = compare.read(KL)
    km_errors = {"atomx": {}, "NIST": {}, "bare": {}}
    gap_errors = {"atomx": {}, "NIST": {}}
    bounds = {}
    for n, r in refs.items():
        lines = r["lines"]
        direct = pair(lines[k]["direct_eV"] for k in LINES)
        theory = pair(lines[k]["theory_eV"] for k in LINES)
        bounds[n] = {
            k: lines[k]["direct_unc_eV"]
            + kl_refs[n]["lines"]["KL" + k[-1]]["direct_unc_eV"]
            for k in LINES
        }
        for key, value in [
            ("bare", preds[n]["bare"]),
            ("atomx", preds[n]["atomx"]),
            ("NIST", theory),
        ]:
            err = km_errors[key][n] = delta(value, direct)
            if key == "bare":
                continue
            prev = kl["panels"]["new"]["errors_eV"][
                "unclipped" if key == "atomx" else "NIST"
            ][n]
            gap_errors[key][n] = pair(err[k] - prev["KL" + k[-1]] for k in LINES)
    panels = {}
    for panel, names in (
        ("all", list(run.NEW)),
        ("unseen", [n for n in run.NEW if n != "Pd"]),
    ):

        def score(d, subset=names):
            return {key: metrics({n: v[n] for n in subset}) for key, v in d.items()}

        km_scores = score(km_errors)
        numeric = all(preds[n]["numerical_pass"] for n in names)
        panels[panel] = dict(
            elements=names,
            numerical_pass=numeric,
            km=km_scores,
            km_minus_kl=score(gap_errors),
            compatible_branches=sum(
                abs(gap_errors["atomx"][n][k]) <= bounds[n][k]
                for n in names
                for k in LINES
            ),
            beats_NIST=numeric
            and all(
                km_scores["atomx"][g] < km_scores["NIST"][g] for g in compare.old.GATES
            ),
        )
    return dict(
        predicted_eV=preds,
        km_errors_eV=km_errors,
        km_minus_kl_errors_eV=gap_errors,
        summed_uncertainties_eV=bounds,
        panels=panels,
    )


def replay(data):
    if data["sources"] != sources():
        raise ValueError("source mismatch")
    result = summarize(data["cases"], data["refs"])
    if data["report"] != result:
        raise ValueError("changed panel scores")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--tsv", type=Path)
    ap.add_argument("--output", type=Path, default=HERE / "ref.json")
    a = ap.parse_args()
    if a.results or a.tsv:
        if not a.results or not a.tsv:
            ap.error("both --results and --tsv required")
        cases = collect(a.results)
        refs = tables(a.tsv)
        report = summarize(cases, refs)
        a.output.write_text(
            json.dumps(
                dict(cases=cases, refs=refs, sources=sources(), report=report),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    report = replay(compare.read(a.output))
    for key, r in report["panels"].items():
        print(key, r["numerical_pass"], r["compatible_branches"], r["beats_NIST"])
        for k, v in r["km"].items():
            print(k, *[round(float(v[t]), 5) for t in compare.old.GATES])
