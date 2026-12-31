"""Validate all raw probes and the measured SCF-to-spectrum comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

from docs.gw_feedback import bench, chain, compare, feedback

HERE = bench.HERE


def max_difference(x, y):
    return float(np.max(np.abs(np.array(x) - np.array(y))))


def timing(folder, n, *, legacy=False, dynamic=False, optimized=False):
    rows = []
    src = bench.sources() if legacy else chain.sources()
    if optimized:
        src = compare.sources()
    for j, tag in enumerate("ABBA"):
        d = folder / str(j)
        row = json.loads((d / "stats.json").read_bytes())
        if (
            row.pop("sources") != src
            or row["method"] != tag
            or row["n"] != n
            or row["identity"] != bench.identity(d)
        ):
            raise ValueError("mismatched method or snapshot")
        if (
            optimized
            and row["solver"] != {"A": "damped_batched", "B": "paired_batched"}[tag]
        ):
            raise ValueError("incorrect solver pairing")
        if row["residuals"][-1] >= 1e-10 or len(row["affinity"]) != 1:
            raise ValueError("residual or affinity")
        with np.load(d / "matrices.npz", allow_pickle=False) as raw:
            if j == 0:
                baseline = dict(raw)
                first = row
            if (
                row["identity"] != first["identity"]
                or row["abacus_sha256"] != first["abacus_sha256"]
                or row["affinity"] != first["affinity"]
            ):
                raise ValueError("different wavefunctions, program or CPU")
            row["matrix_errors"] = {
                k: max_difference(raw[k], v) for k, v in baseline.items()
            }
        s = row["spectra"]
        if set(s) != (
            {"ks", "qp", "fixed", "static", "dynamic"}
            if dynamic
            else {"ks", "qp", "bse"}
        ):
            raise ValueError("unexpected set of optical outputs")
        row["max_curve_error"] = max(
            max_difference(s[t][k], first["spectra"][t][k])
            for t in s
            for k in ("real", "imag")
        )
        moment = {k: v["moment"] for k, v in s.items() if "moment" in v}
        if dynamic:
            moment.update({k: row["extra"][k] for k in ("fixed_moment", "moment")})
        if j == 0:
            first_moment = moment
        row["max_moment_error"] = max(
            abs(v - first_moment[k]) for k, v in moment.items()
        )
        if not (
            max(row["matrix_errors"].values()) < 1e-8
            and max(row["max_curve_error"], row["max_moment_error"]) < 1e-6
        ):
            raise ArithmeticError("failed equality comparison")
        rows.append(row)
    a, b, c, d = rows
    paired = [a["wall"] / b["wall"], d["wall"] / c["wall"]]
    guard = all(max(r["load"]) <= 8 and r["cpu"] / r["wall"] >= 0.95 for r in rows)
    return dict(
        guard=guard,
        paired=paired,
        wall_ratio=(a["wall"] + d["wall"]) / (b["wall"] + c["wall"]),
        runs=rows,
    )


def export(root):
    src = feedback.sources()
    cases = {}
    for n in (2, 3, 4):
        record = json.loads((root / f"d{n}.json").read_bytes())
        row = record["result"]
        if (
            record["sources"] != src
            or row["n"] != n
            or not row["fast"]
            or row["residuals"][-1] >= 1e-10
            or row["residual"] >= 1e-8
        ):
            raise ValueError("mismatched dynamic archive")
        cases[f"n{n}"] = row
    return dict(
        sources=compare.sources(),
        cases=cases,
        previous=timing(root / "abba4", 4, legacy=True),
        static=timing(root / "chain4", 4),
        optimized=timing(root / "compare4", 4, optimized=True),
        first_dynamic=timing(root / "dyn3", 3, dynamic=True),
        retry_dynamic=timing(root / "dyn3quiet", 3, dynamic=True),
        dynamic=timing(root / "dyn3solo", 3, dynamic=True),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "feedback.json")
    a = p.parse_args()
    report = export(a.root)
    a.out.write_text(json.dumps(report, allow_nan=False) + "\n")
