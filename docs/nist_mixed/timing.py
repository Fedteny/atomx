"""Revalidate complete single-vacancy pairs, signed poles, and cold-process timings."""

import argparse
import json
import math
from pathlib import Path

from docs.nist_mixed import fast
from docs.nist_p0 import compare
from docs.nist_spin import breit, qed
from docs.non_xas import xes


def sources():
    return fast.sources() | {"docs/nist_mixed/timing.py": xes.digest(Path(__file__))}


def collect(folder):
    before = fast.sources()

    def record(job):
        row = compare.read(folder / f"{job}.json")
        if row.pop("sources") != before or row["job"] != job:
            raise ValueError("changed timed source")
        if job != "match":
            wall, user, system, peak = (folder / f"{job}.time").read_text().split()
            row["external"] = dict(
                wall_s=float(wall),
                user_s=float(user),
                system_s=float(system),
                peak_KiB=int(peak),
            )
        return row

    return dict(
        sources=sources(), match=record("match"), runs=[record(j) for j in fast.ORDER]
    )


def matched(row):
    states = row["states"]
    old = compare.read(fast.old.HERE / "fast.json")["abba"][1]["result"]["states"]
    holes = compare.read(qed.HERE / "qed.json")["cases"]
    if row["job"] != "match" or states.keys() != xes.PANEL.keys():
        raise ValueError("incomplete verification")
    for n, d in states.items():
        if d.keys() != breit.HOLES.keys():
            raise ValueError("missing vacancy")
        for h, groups in d.items():
            if (
                set(groups) != set(fast.MODES)
                or groups["original"]["spinor_sha256"]
                != old[n]["holes"][h]["spinor_sha256"]
            ):
                raise ValueError("wrong original vacancy")
            for k in fast.MODES[1:]:
                other = groups[k]
                if (
                    not abs(other["energy_delta_Ha"]) < 1e-8
                    or not 0 <= other["max_drift_Ha"] < 1e-8
                    or other["distances"].keys()
                    != holes[n]["120"][h]["occupation"].keys()
                    or not all(0 <= v < 1e-7 for v in other["distances"].values())
                ):
                    raise ValueError("changed occupied orbitals")
    return states


def ratio(rows):
    a, b, c, d = rows
    return dict(seconds=rows, forward=a / b, reverse=d / c, paired=(a + d) / (b + c))


def summarize(data):
    if data["sources"] != sources():
        raise ValueError("invalid source")
    checks = matched(data["match"])
    runs = data["runs"]
    for row, job in zip(runs, fast.ORDER, strict=True):
        mode = fast.MODES["ABC".index(job[0])]
        perf = row["external"]
        if (
            row["job"] != job
            or row["workers"] != 4
            or len(row["affinity"]) != 4
            or len(set(row["affinity"])) != 4
            or row["affinity"] != runs[0]["affinity"]
            or not all(math.isfinite(t) and t > 0 for t in perf.values())
            or not 0 < row["pipeline_s"] <= perf["wall_s"] + 0.005
            or len(row["load1"]) != 2
            or not all(0 <= v < math.inf for v in row["load1"])
        ):
            raise ValueError("invalid measurement")
        if fast.score(row["states"]) != row["report"]:
            raise ValueError("changed score")
        for n, case in row["states"].items():
            if not 0 < case["neutral"]["wall_s"] <= row["pipeline_s"]:
                raise ValueError("invalid neutral timing")
            for h in breit.HOLES:
                item = case[h]
                s = item["state"]
                if (
                    s["spinor_sha256"] != checks[n][h][mode]["spinor_sha256"]
                    or not 0 < item["wall_s"] <= row["pipeline_s"]
                    or not 0 < s["iterations"] <= 160
                    or (item["warmup"] is not None) != (mode == "projected")
                    or (
                        mode == "projected"
                        and not (
                            s["residual"] <= 1e-10
                            and 0 < item["warmup"]["wall_s"] < item["wall_s"]
                            and 0 < item["warmup"]["iterations"] <= 160
                        )
                    )
                ):
                    raise ValueError("changed timed state")
    quiet = all(v < 8 for r in runs for v in r["load1"])
    costs = {}
    for mode, i in zip(fast.MODES[1:], (1, 2), strict=True):
        ordered = [runs[j] for j in (0, i, -1 - i, -1)]
        elapsed = ratio([r["external"]["wall_s"] for r in ordered])
        costs[mode] = dict(
            external=elapsed,
            controlled_ratio=elapsed["paired"] if quiet else None,
            tenfold=quiet and min(elapsed["forward"], elapsed["reverse"]) >= 10,
            cpu=ratio(
                [r["external"]["user_s"] + r["external"]["system_s"] for r in ordered]
            ),
            hole_worker_sum=ratio(
                [
                    sum(
                        v[h]["wall_s"]
                        for v in r["states"].values()
                        for h in breit.HOLES
                    )
                    for r in ordered
                ]
            ),
            neutral_worker_sum=ratio(
                [
                    sum(v["neutral"]["wall_s"] for v in r["states"].values())
                    for r in ordered
                ]
            ),
        )
    return dict(load_pass=quiet, costs=costs)


def replay(data):
    result = summarize(data)
    if result != data["report"]:
        raise ValueError("archived speed differs")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--output", type=Path, default=fast.HERE / "fast.json")
    args = p.parse_args()
    if args.raw:
        data = collect(args.raw)
        data["report"] = summarize(data)
        args.output.write_text(
            json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
        )
    print(replay(compare.read(args.output)))
