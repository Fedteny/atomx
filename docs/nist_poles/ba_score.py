"""Rebuild six Ba pole shifts, four photons and all same-final intervals."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from docs.nist_poles import ba

old = ba.score
read = old.compare.read
EV = old.EV
lm = old.lm


def metrics(errors, extra):
    a = [abs(errors[k]) for k in lm.LINES]
    b = [abs(errors[k]) for k in lm.CYCLES]
    return dict(
        mae_eV=math.fsum(a) / len(a),
        maximum_eV=max(a),
        split_eV=math.fsum(b) / len(b),
        extra_eV=math.fsum(map(abs, extra)) / len(extra),
    )


def reduce_case(d, control, archive):
    grid = d["grid"]
    if (
        d["spin"] != archive["spinor_sha256"]
        or d["sources"] != ba.sources()
        or not max(d["projection"].values()) < 1e-7
        or not 0 < d["peak_KiB"] <= d["external"][-1] < 4 * 1024**2
        or not 0 < d["wall_s"] <= d["external"][0] + 0.01
    ):
        raise ValueError("mismatched inputs or resources")
    expected = {
        (t["hole"], k, t["j2"]): (len(t["pairs"]), sum(e > 0 for e in t["full"]))
        for t in archive["targets"]
        for k in t["kappas"]
    }
    for r in d["rows"]:
        if expected.pop((r["hole"], r["k"], r["j2"]), None) != (r["count"], r["open"]):
            raise ValueError("missing or duplicate target")
    if expected:
        raise ValueError("missing angular blocks")
    for r in d["rows"] + d["checks"]:
        if not (
            0 <= r["relative"] < 3e-10
            and 0 <= r["steps"] <= 160
            and np.isfinite(r["sea"])
            and r["sea"] <= 0
        ):
            raise ArithmeticError("invalid scattering solve")
        for key in ("actual", "common"):
            _, width, error = r[key]
            if not (np.isfinite(r[key]).all() and width >= 0 and 0 <= error < 1e-8):
                raise ArithmeticError("invalid surface flux")
    checks = {
        (t["k"], t["j2"]): t["full"]
        for t in control["cases"]["fine" if grid == "neutral" else grid]["rows"]
    }
    err = max(
        np.max(abs(np.array(r["actual"][:2]) * EV - checks.pop((r["k"], r["j2"]))))
        for r in d["checks"]
    )
    if checks or err >= 0.001:
        raise ArithmeticError("3p4d control")
    totals = {}
    for tag in ("common", "actual"):
        totals[tag] = {}
        for h in ba.ba.LABELS:
            rows = [r[tag] for r in d["rows"] if r["hole"] == h]
            totals[tag][h] = [math.fsum(t[i] for t in rows) * EV for i in range(2)]
    return totals, float(err)


def angular_changes(d, archive, modes, delta):
    """Group all paired changes by outgoing partial wave after propagation."""
    out = {h: {} for h in ba.ba.LABELS}
    for a, b in zip(d["rows"], archive["rows"], strict=True):
        if (a["hole"], a["k"], a["j2"]) != (b["hole"], b["k"], b["j2"]):
            raise ValueError("mismatched saved angular order")
        ell = ba.ba.ir.mb.l_of_kappa(a["k"])
        v = out[a["hole"]].setdefault(str(ell), dict(free=0.0, full=0.0, common=0.0))
        for tag in v:
            x = a["common"][0] if tag == "common" else b[tag]["total"][0]
            v[tag] += (a["actual"][0] - x) * EV
    for h, shell in out.items():
        for tag in ("free", "full", "common"):
            prev = delta["common"][h] if tag == "common" else modes[tag]["shifts"][h]
            if (
                abs(
                    math.fsum(v[tag] for v in shell.values())
                    - (delta["actual"][h] - prev)
                )
                >= 1e-10
            ):
                raise ArithmeticError("partial-wave closure")
    return out


def replay(data):
    src = read(old.TABLE)
    ref = old.replay(src)
    modes = ref["cases_eV"]["Ba"]
    extra = [v for v in ref["extra_eV"]["rows"] if v["element"] == "Ba"]
    errors = {k: ref["errors_eV"][k]["Ba"] for k in ("free", "full", "NIST")}
    diffs = {k: [v["errors"][k] for v in extra] for k in errors}
    control = read(ba.coupled.OUT)
    channels = json.loads(old.gzip.decompress(old.ARCHIVE.read_bytes()))["Ba"]
    parent = read(ba.ba.REF)["cases"]["Ba"]
    totals = {}
    checks = {}
    free = {}
    if data.keys() != channels.keys():
        raise ValueError("grid mismatch")
    for grid, d in data.items():
        if d["grid"] != grid:
            raise ValueError("incorrect grid")
        totals[grid], checks[grid] = reduce_case(d, control, channels[grid])
        free[grid] = old.reduce_channels(channels[grid], parent[grid])["free"]
    results = {}
    for tag in ("common", "actual"):
        shifts = {}
        for g in data:
            shifts[g] = {h: p[0] - free[g][h]["pv"] for h, p in totals[g][tag].items()}
        delta = shifts["fine"]
        move = lm.observables({k: delta[k[2:]] - delta[k[:2]] for k in lm.LINES})
        errors[tag] = {k: errors["free"][k] + move[k] for k in move}
        diffs[tag] = [
            v["errors"]["free"] - delta[v["lines"][0][:2]] + delta[v["lines"][1][:2]]
            for v in extra
        ]
        lines = {k: modes["free"]["lines"][k] + move[k] for k in move}
        changes = {}
        for g, kind in (("base", "surface"), ("neutral", "radial")):
            dx = {h: shifts[g][h] - delta[h] for h in delta}
            dif = lm.observables(
                {
                    k: dx[k[2:]]
                    - dx[k[:2]]
                    + modes["free"]["changes"][kind]["lines"][k]
                    for k in lm.LINES
                }
            )
            dw = {h: totals[g][tag][h][1] - totals["fine"][tag][h][1] for h in delta}
            changes[kind] = dict(lines=dif, width=dw, shifts=dx)
        results[tag] = dict(
            shifts_eV=shifts,
            lines_eV=lines,
            changes=changes,
            numerical_pass=modes["free"]["numerical_pass"]
            and all(
                abs(x) < 0.01
                for v in changes.values()
                for part in v.values()
                for x in part.values()
            ),
        )
    return dict(
        by_ell_eV=angular_changes(
            data["fine"],
            channels["fine"],
            modes,
            {k: v["shifts_eV"]["fine"] for k, v in results.items()},
        ),
        cases=results,
        totals_eV=totals,
        control_error_eV=checks,
        errors_eV=errors,
        extra_errors_eV=diffs,
        scores={k: metrics(errors[k], diffs[k]) for k in errors},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    args = p.parse_args()
    if args.folder:
        data = {}
        for g in ba.base.GRIDS:
            row = read(args.folder / f"ba-{g}_.json")
            row["external"] = list(
                map(float, (args.folder / f"{g}.time").read_text().split())
            )
            data[g] = row
        ba.OUT.write_text(
            json.dumps(
                dict(cases=data, report=replay(data)),
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        )
    d = read(ba.OUT)
    if replay(d["cases"]) != d["report"]:
        raise ValueError("report drift")
    print(d["report"]["scores"])
