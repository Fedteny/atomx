"""Import NIST SRD 128 pairs and score a predeclared extension of the KL panel."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

from atomx.constants import HARTREE_EV
from docs.nist_next import restart, run
from docs.nist_p0 import compare
from docs.non_xas import xes

HERE = run.HERE
SHA = {
    "Ba": "b0a5b9965e96c13c8c8104b62b230fff65d3ae34191f7c17e6d94e55dbcb192f",
    "Cd": "6db9e27c0c5bd6d137816e9046407d4c9962be471acfdf27e17a1068e8ef6d31",
    "Pd": "36fd5f582a2a4eb1d3dd7e72cb1823b9715be1477c2ded7b388bc77afff1961b",
    "Sr": "9c3f515180f290988f25c5ff2763c100d55fee589c1dc28720509162a52b6b4d",
    "Xe": "34779b26a40671d7a8c43176167c3948ad6545a5c696e60dc42f1cc9442b9b06",
}


def read_tables(folder):
    entries = {}
    for name in run.NEW:
        p = folder / f"{name}.tsv"
        raw = p.read_text().splitlines()
        if xes.digest(p) != SHA[name] or raw[4].split("\t")[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ]:
            raise ValueError("unknown NIST export")
        lines = {}
        for r in csv.reader(raw[5:], delimiter="\t"):
            if len(r) < 3 or r[2] not in xes.LINES:
                continue
            if len(r) != 13 or r[0] != name or r[1] or r[2] in lines:
                raise ValueError("ambiguous transition")
            lines[r[2]] = dict(
                theory_eV=float(r[3]),
                theory_unc_eV=float(r[4]),
                direct_eV=float(r[5]),
                direct_unc_eV=float(r[6]),
                blend=r[11],
                ref=r[12],
            )
        entries[name] = dict(url=xes.URL.format(name), sha256=SHA[name], lines=lines)
    check_refs(entries)
    return entries


def check_refs(entries):
    if entries.keys() != run.NEW.keys():
        raise ValueError("incomplete reference panel")
    for name, ref in entries.items():
        if (
            ref["url"] != xes.URL.format(name)
            or ref["sha256"] != SHA[name]
            or set(ref["lines"]) != set(xes.LINES)
        ):
            raise ValueError("invalid reference")
        for r in ref["lines"].values():
            if (
                r["blend"]
                or not r["ref"]
                or not all(
                    0 < r[k] < math.inf
                    for k in (
                        "theory_eV",
                        "direct_eV",
                        "theory_unc_eV",
                        "direct_unc_eV",
                    )
                )
            ):
                raise ValueError("missing or blended line")


def collect(folder):
    cases = {}
    for name, inputs in run.NEW.items():
        case = cases[name] = {}
        for task in run.TASKS:
            damped = name == "Pd" and task.startswith("v")
            suffix = "-damped" if damped else ""
            sources = restart.sources() if damped else run.sources()
            row = compare.read(folder / f"{name}-{task}{suffix}.json")
            if (row["name"], row["inputs"], row["task"], row["sources"]) != (
                name,
                list(inputs),
                task,
                sources,
            ):
                raise ValueError("calculation provenance mismatch")
            case[task] = row["result"]
    return cases


def state(d, m):
    if not (
        0 <= d["residual"] <= 1e-9
        and 0 <= d["update"] <= 1e-8
        and re.fullmatch("[0-9a-f]{64}", d["spinor_sha256"])
        and d["nucleus"]["model"] == "fermi"
        and d["nucleus"]["requested_mass_number"] == m
    ):
        raise ValueError("invalid state")


def holes(name, result):
    z, m, config = run.ALL[name]
    expected = run.kl.ke._parent(z, config)
    if result.keys() != run.kl.LABELS.keys():
        raise ValueError("missing hole")
    e = {}
    for h, d in result.items():
        state(d, m)
        occ = {
            s.label: s.occupation - int(s.label == run.kl.LABELS[h]) for s in expected
        }
        v = d["terms_Ha"]
        shift = d["delta_Ha"]
        if (
            d["occupation"] != occ
            or d["orbital_Ha"].keys() != occ.keys()
            or not all(-math.inf < x < 0 for x in d["orbital_Ha"].values())
            or (d["J2"], d["parity"]) != run.breit.HOLES[h]
            or set(v) != {"DF", "VP", "Breit"}
            or set(shift) != {"freq", "nms", "sms"}
            or not 0 <= d["max_same_kappa_overlap"] <= 1e-7
            or not 0 < d["wk_Ha"] < -v["VP"]
            or not abs(d["static_minus_dbsr_Ha"]) <= 1e-5
            or not abs(d["static_Ha"] - v["Breit"] - d["static_minus_dbsr_Ha"]) < 1e-12
            or not abs(d["zero_Ha"] - d["static_Ha"]) < 1e-8
            or not abs(d["finite_Ha"] - d["static_Ha"] - shift["freq"]) < 1e-12
            or set(d["csf_minus_trace_Ha"]) != {"static", "finite", "nms", "sms"}
            or not all(abs(x) < 1e-8 for x in d["csf_minus_trace_Ha"].values())
        ):
            raise ValueError(f"{name} {h}: vacancy ledger drift")
        e[h] = (
            v["DF"]
            + v["Breit"]
            + v["VP"]
            + d["shabaev_Ha"]
            + d["wk_Ha"]
            + sum(shift.values())
        )
    return compare.old.doublet(*[(e["K"] - e[h]) * HARTREE_EV for h in ("L2", "L3")])


def prediction(name, case):
    z, m, config = run.NEW[name]
    if case.keys() != run.TASKS.keys():
        raise ValueError("missing or unexpected calculation")
    bare = {k: holes(name, case[k]) for k in ("h120", "h160")}
    shifts = {}
    for key in ("v200", "v160"):
        row = case[key]
        state(row, m)
        ns, limits = run.TASKS[key]
        if (
            set(row["eps_Ha"]) != {s.label for s in run.kl.ke._parent(z, config)}
            or not all(
                -math.inf < x < 0 for x in [row["energy_Ha"], *row["eps_Ha"].values()]
            )
            or set(row["partial"]) != set(map(str, limits))
            or any(
                row["nucleus"] != v["nucleus"] for t in bare for v in case[t].values()
            )
        ):
            raise ValueError("neutral reference mismatch")
        for l in limits:
            d = row["partial"][str(l)]
            if (
                not 0 <= d["gram"] < 1e-7
                or set(d["counts"]) != {str(k) for k in range(-l - 1, l + 1) if k}
                or not all(ns // 2 < x < ns for x in d["counts"].values())
                or d["terms_Ha"].keys() != run.kl.LABELS.keys()
                or not all(
                    0 <= p["width"] < math.inf and p["channels"] > 0
                    for p in d["terms_Ha"].values()
                )
            ):
                raise ValueError("invalid virtual space")
            shifts[key, l] = compare.parts(d)["beyond_spherical"]
    main = shifts["v200", 11]
    drift = dict(
        hole=compare.combine(bare["h160"], bare["h120"], -1),
        neutral=compare.combine(shifts["v160", 11], main, -1),
        angular=compare.combine(shifts["v200", 10], main, -1),
    )
    return dict(
        previous=bare["h120"],
        unclipped=compare.combine(bare["h120"], main),
        correction_eV=main,
        changes_eV=drift,
        numerical_pass=all(abs(x) < 0.01 for p in drift.values() for x in p.values()),
    )


def controls(folder):
    data = {}
    for name, inputs in xes.PANEL.items():
        row = compare.read(folder / f"{name}-h120.json")
        if (row["name"], row["inputs"], row["task"], row["sources"]) != (
            name,
            list(inputs),
            "h120",
            run.sources(),
        ):
            raise ValueError("vacancy control provenance mismatch")
        data[name] = row["result"]
    return data


def compare_controls(rows):
    if rows.keys() != xes.PANEL.keys():
        raise ValueError("missing reference states")
    refs = compare.read(run.qed.HERE / "qed.json")["cases"]
    mags = compare.read(run.qed.HERE / "breit.json")["cases"]
    frozen = compare.read(compare.HERE / "comparison.json")["energies_eV"]["previous"]
    out = {}
    for name, case in rows.items():
        pair = holes(name, case)
        gaps = []
        for h, d in case.items():
            q = refs[name]["120"][h]
            mag = mags[name]["120"]["states"][h]
            if (
                d["occupation"] != q["occupation"]
                or d["nucleus"] != q["nucleus"]
                or mag["spinor_sha256"] != q["spinor_sha256"]
            ):
                raise ValueError("reference state mismatch")
            gaps.extend(
                [
                    abs(q["wk_Ha"] - d["wk_Ha"]),
                    abs(q["se_Ha"]["shabaev"] - d["shabaev_Ha"]),
                ]
            )
            for key, ref in [("terms_Ha", q), ("orbital_Ha", mag), ("delta_Ha", mag)]:
                gaps.extend(abs(v - ref[key][k]) for k, v in d[key].items())
        diff = max(abs(v - frozen[name][k]) for k, v in pair.items())
        if not all(x < 1e-8 for x in gaps) or not diff < 1e-6:
            raise ValueError("vacancy contribution mismatch")
        out[name] = dict(max_Ha=max(gaps), max_eV=diff)
    return out


def panel(energies, refs):
    direct = {
        n: compare.old.doublet(*(r["lines"][k]["direct_eV"] for k in xes.LINES))
        for n, r in refs.items()
    }
    errors, metrics = {}, {}
    for key, d in energies.items():
        errors[key], metrics[key] = compare.score({n: d[n] for n in refs}, direct)
    wins = {
        k: all(metrics["unclipped"][g] < metrics[k][g] for g in compare.old.GATES)
        for k in ("NIST", "previous")
    }
    return dict(
        direct_eV=direct,
        errors_eV=errors,
        metrics=metrics,
        beats_all_three=wins,
        sensitivity=compare.sensitivity(errors, refs),
    )


def summarize(cases, refs):
    if cases.keys() != run.NEW.keys():
        raise ValueError("incomplete prediction panel")
    pred = {n: prediction(n, cases[n]) for n in run.NEW}
    check_refs(refs)
    frozen = compare.run()
    previous = {
        n: v for n, v in compare.read(xes.HERE / "nist.json").items() if n != "Ne"
    }
    energies = {
        k: dict(frozen["energies_eV"][k]) for k in ("NIST", "previous", "unclipped")
    }
    for n, d in pred.items():
        for k in ("previous", "unclipped"):
            energies[k][n] = d[k]
        energies["NIST"][n] = compare.old.doublet(
            *(refs[n]["lines"][k]["theory_eV"] for k in xes.LINES)
        )
    panels = {
        name: panel(energies, items)
        for name, items in (
            ("development", previous),
            ("new", refs),
            ("combined", previous | refs),
        )
    }
    passed = all(p["numerical_pass"] for p in pred.values())
    return dict(
        predictions=pred,
        panels=panels,
        numerical_pass=passed,
        beats_NIST=passed
        and all(p["beats_all_three"]["NIST"] for p in panels.values()),
    )


def sources():
    return restart.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [
            HERE / "hold.py",
            run.qed.HERE / "qed.json",
            run.qed.HERE / "breit.json",
            HERE / "nist.json",
            Path(compare.__file__).resolve(),
            compare.HERE / "comparison.json",
            xes.HERE / "nist.json",
        ]
    }


def replay(data):
    if data["sources"] != sources():
        raise ValueError("stale reference or implementation")
    if compare_controls(data["controls"]) != data["control_drift"]:
        raise ValueError("drift in control replay")
    out = summarize(data["cases"], compare.read(HERE / "nist.json"))
    if data["report"] != out:
        raise ValueError("report drift")
    return out


def save(p, data):
    p.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--import-tsv", type=Path)
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    if args.import_tsv:
        save(HERE / "nist.json", read_tables(args.import_tsv))
    if args.results:
        control = controls(args.results)
        drift = compare_controls(control)
        cases = collect(args.results)
        report = summarize(cases, compare.read(HERE / "nist.json"))
        save(
            HERE / "hold.json",
            dict(
                sources=sources(),
                controls=control,
                control_drift=drift,
                cases=cases,
                report=report,
            ),
        )
    if args.results or not args.import_tsv:
        report = replay(compare.read(HERE / "hold.json"))
        print(report["numerical_pass"], report["beats_NIST"])
        for key, p in report["panels"].items():
            print(key, p["metrics"])
