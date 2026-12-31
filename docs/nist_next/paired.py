"""Import and verify complete ABBA runs including external process timing."""

import argparse
import json
import statistics
from pathlib import Path

from docs.nist_next import run, speed
from docs.nist_p0 import compare, perf

ORDER = ("a1-standard", "b1-reuse", "b2-reuse", "a2-standard")


def read(folder):
    rows = []
    for key in ORDER:
        d = compare.read(folder / f"{key}.json")
        wall, cpu, system, rss = (folder / f"{key}.time").read_text().split()
        d.update(
            elapsed_s=float(wall),
            user_s=float(cpu),
            system_s=float(system),
            peak_KiB=int(rss),
        )
        rows.append(d)
    return rows


def verify(rows):
    if len(rows) != len(ORDER):
        raise ValueError("incomplete timing run")
    sources = speed.sources()
    archive = compare.run()
    reference = archive["energies_eV"]["unclipped"]
    direct = {
        n: compare.old.doublet(*(d["lines"][k]["direct_eV"] for k in run.xes.LINES))
        for n, d in compare.read(run.xes.HERE / "nist.json").items()
        if n != "Ne"
    }
    for key, row in zip(ORDER, rows, strict=True):
        if (
            row["mode"] != key.split("-")[1]
            or row["workers"] != 4
            or row["sources"] != sources
            or len(row["load1"]) != 2
            or not all(0 <= x < float("inf") for x in row["load1"])
            or not 0 < row["pipeline_s"] <= row["elapsed_s"] < float("inf")
            or not 0 < row["user_s"] < float("inf")
            or not row["peak_KiB"] > 0
        ):
            raise ValueError("invalid order, workload, timing or provenance")
        d = row["result"]
        energies = d["energies_eV"]
        if energies.keys() != reference.keys():
            raise ValueError("changed panel")
        errors, metrics = compare.score(energies, direct)
        if errors != d["direct_error_eV"] or metrics != d["metrics"]:
            raise ValueError("inconsistent scores")
        for n, old in reference.items():
            if old.keys() != energies[n].keys() or not all(
                abs(v - energies[n][k]) < 1e-6 for k, v in old.items()
            ):
                raise ValueError("inconsistent photons")
            if row["mode"] == "reuse":
                stats = d["stats"][n]
                if (
                    stats["holes"].keys() != run.breit.HOLES.keys()
                    or not 0 <= stats["max_drift_eV"] < 1e-6
                ):
                    raise ValueError("incomplete vacancies")
                for h in stats["holes"].values():
                    if not (
                        0 <= h["max_drift_Ha"] < 1e-8
                        and 0 <= h["update"] <= 1e-8
                        and 0 <= h["residual"] <= 1e-9
                        and h["hits"] >= 0
                        and h["misses"] > 0
                        and len(h["spinor_sha256"]) == 64
                    ):
                        raise ValueError("vacancy drift")
    a, b, c, d = [r["elapsed_s"] for r in rows]
    ok = max(v for r in rows for v in r["load1"]) < perf.LIMIT
    ratio = statistics.mean([a, d]) / statistics.mean([b, c])
    return dict(
        load_pass=ok,
        load_limit=perf.LIMIT,
        observed_ratios=[a / b, d / c],
        observed_ratio=ratio,
        controlled_ratio=ratio if ok else None,
        tenfold=ok and min(a / b, d / c) >= 10,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    results = []
    for p in args.folders:
        rows = read(p)
        summary = verify(rows)
        print(summary)
        results.append(dict(runs=rows, summary=summary))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
