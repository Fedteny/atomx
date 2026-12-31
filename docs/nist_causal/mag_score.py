"""Compare C+B with C and the artificial sign-reversed vertex on matched orbitals."""

import argparse
import json
from pathlib import Path

from docs.nist_causal import magnetic as m
from docs.nist_dynamics import heavy
from docs.nist_p0 import compare
from docs.nist_poles import blind, fast, panel
from docs.non_xas import xes

OUT = m.HERE / "magnetic.json"


def sources():
    return m.sources() | {
        str(f.relative_to(xes.ROOT)): xes.digest(f)
        for f in (
            Path(__file__).resolve(),
            Path(panel.__file__).resolve(),
            Path(compare.__file__).resolve(),
            fast.ARCHIVE,
            heavy.OUT,
            blind.RAW,
            panel.lab.OUT,
        )
    }


def reference():
    return {
        n: r["neutral"]
        for group in (
            compare.read(fast.ARCHIVE)["runs"][1]["states"],
            compare.read(heavy.OUT)["cases"],
            compare.read(blind.RAW)["cases"],
        )
        for n, r in group.items()
    }


def increments(row):
    parts = {
        s: compare.parts(dict(terms_Ha=terms))["beyond_spherical"]
        for s, terms in row["terms"].items()
    }
    correction = compare.combine(parts["1"], parts["0"], -1)
    odd = {k: (v - parts["-1"][k]) * 0.5 for k, v in parts["1"].items()}
    return dict(delta=correction, odd=odd, even=compare.combine(correction, odd, -1))


def report(cases):
    if set(cases) != set(m.PANEL):
        raise ValueError("changed panel")
    old = reference()
    checks = {}
    diff = {}
    errors = {k: {} for k in ("C", "C+B", "theory")}
    for n, _, base, theory, _, _ in panel.rows():
        cases_n = cases[n]
        if set(cases_n) != {f"{ns}_{l}" for ns, l in m.GRIDS}:
            raise ValueError("grid")
        for key, r in cases_n.items():
            if max(r["gram"], r["equation"]) >= 1e-7 or r["update"] >= 1e-8:
                raise ValueError("DHF")
            if key.startswith("200_") and r["spinor"] != old[n]["spinor_sha256"]:
                raise ValueError(f"spinors {n}")
        r = cases_n["200_11"]
        if r["counts"] != old[n]["counts"]:
            raise ValueError(f"counts {n}")
        checks[n] = max(
            abs(r["terms"]["0"][h][k] - v)
            for h, terms in old[n]["terms_Ha"].items()
            for k, v in terms.items()
            if k != "channels"
        )
        if checks[n] >= 1e-8:
            raise ValueError(f"charge-only {n} {checks[n]}")
        data = {key: increments(v) for key, v in cases_n.items()}
        main = data.pop("200_11")
        diff[n] = main | {
            "drift": {
                key: compare.combine(row["delta"], main["delta"], -1)
                for key, row in data.items()
            }
        }
        errors["C"][n] = base
        errors["C+B"][n] = compare.combine(base, main["delta"])
        errors["theory"][n] = theory
    return dict(
        difference_eV=diff,
        coulomb_Ha=checks,
        errors_eV=errors,
        summary={k: compare.old.score(v) for k, v in errors.items()},
    )


def pack(path):
    cases = {n: {} for n in m.PANEL}
    src = m.sources()
    for n, group in cases.items():
        for ns, l in m.GRIDS:
            d = compare.read(path / f"{n}-{ns}-{l}.json")
            if d["sources"] != src or d["job"] != [n, ns, l]:
                raise ValueError("identity")
            group[f"{ns}_{l}"] = d["result"]
    return dict(
        sources=sources(),
        run=compare.read(path / "run.json"),
        cases=cases,
        report=report(cases),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    d = pack(a.directory)
    print(d["report"]["summary"])
    a.output.write_text(json.dumps(d, allow_nan=False) + "\n")
