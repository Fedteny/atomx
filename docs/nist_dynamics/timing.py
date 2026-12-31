"""Recheck the shared-field experiment, including both orders."""

import argparse
import json
import math
from pathlib import Path

from docs.nist_dynamics import fast
from docs.nist_mixed import timing
from docs.nist_p0 import compare
from docs.non_xas import xes


def sources():
    return fast.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (Path(__file__).resolve(), Path(timing.__file__).resolve())
    }


def collect(folder):
    ref = fast.sources()

    def read(job):
        r = compare.read(folder / f"{job}.json")
        wall, user, system, rss = (folder / f"{job}.time").read_text().split()
        if r.pop("sources") != ref or r["job"] != job:
            raise ValueError("changed timed code")
        return r | dict(
            external=dict(
                wall_s=float(wall),
                user_s=float(user),
                system_s=float(system),
                peak_KiB=int(rss),
            )
        )

    return dict(
        sources=sources(),
        verification=read("match"),
        runs=[read(j) for j in fast.ORDER],
    )


def summarize(data):
    if data["sources"] != sources():
        raise ValueError("changed sources")
    runs = data["runs"]
    validation = data["verification"]
    checks = validation["states"]
    legs = {"neutral", *fast.breit.HOLES}
    if checks.keys() != xes.PANEL.keys():
        raise ValueError("missing element")
    maximum = dict(orbital_Ha=0.0, distance=0.0, total_Ha=0.0, equation=0.0)
    for n, d in checks.items():
        z, _, c = xes.PANEL[n]
        shells = fast.seed.ke._parent(z, c)
        labels = {s.label for s in shells}
        if d.keys() != legs:
            raise ValueError("missing state")
        for item in d.values():
            if (
                item["distances"].keys() != labels
                or item["orbital_deltas_Ha"].keys() != labels
                or not all(0 <= v < 1e-7 for v in item["distances"].values())
                or not abs(item["total_Ha"]) < 1e-8
                or not 0 <= item["equation"] <= 1e-10
                or not all(abs(v) < 1e-8 for v in item["orbital_deltas_Ha"].values())
            ):
                raise ValueError("changed reference")
            for key, v in dict(
                orbital_Ha=max(map(abs, item["orbital_deltas_Ha"].values())),
                distance=max(item["distances"].values()),
                total_Ha=abs(item["total_Ha"]),
                equation=item["equation"],
            ).items():
                maximum[key] = max(maximum[key], v)
    for job, r in zip(("match", *fast.ORDER), [validation, *runs], strict=True):
        cost = r["external"]
        if (
            job != r["job"]
            or r["workers"] != 4
            or r["affinity"] != [16, 17, 18, 19]
            or len(r["load1"]) != 2
            or not all(0 <= x < math.inf for x in r["load1"])
            or not all(0 < x < math.inf for x in cost.values())
            or not 0 < r["pipeline_s"] <= cost["wall_s"] + 0.005
            or cost["peak_KiB"] > 3 * 1024**2
        ):
            raise ValueError("invalid timing")
        if job == "match":
            continue
        if fast.score(r["states"]) != r["report"]:
            raise ValueError("score drift")
        for n, case in r["states"].items():
            z, _, c = xes.PANEL[n]
            count = len({s.kappa for s in fast.seed.ke._parent(z, c)})
            for h, row in case.items():
                d = row if h == "neutral" else row["state"]
                if (
                    not 0 < row["wall_s"] <= r["pipeline_s"]
                    or not 0 < d["iterations"] <= 160
                    or d["spinor_sha256"] != checks[n][h][job[0]]
                    or (
                        job[0] == "B"
                        and (
                            d["factorizations"] != count
                            or not 0 <= d["applied_orbital_update_norm"] <= 1e-8
                            or d["relative_equation_residual"]
                            != checks[n][h]["equation"]
                        )
                    )
                ):
                    raise ValueError("state or timing changed")
                if h == "neutral":
                    if (
                        not 0
                        < d["seed_s"]
                        < d["scf_s"]
                        < d["scf_s"] + d["poles_s"]
                        <= d["wall_s"]
                    ):
                        raise ValueError("invalid neutral timing")
                elif not (
                    0 < row["warmup"]["wall_s"] < row["wall_s"]
                    and 0 <= d["residual"] <= 1e-10
                ):
                    raise ValueError("invalid hole timing")
    controlled = all(x < 8 for r in runs for x in r["load1"])

    def ratio(func):
        return timing.ratio(
            [math.fsum(func(d) for d in r["states"].values()) for r in runs]
        )

    stages = {
        k: ratio(lambda d, key=k: d["neutral"][key])
        for k in ("seed_s", "scf_s", "poles_s", "wall_s")
    }
    stages["neutral_after_seed_s"] = ratio(
        lambda d: d["neutral"]["scf_s"] - d["neutral"]["seed_s"]
    )
    stages["holes_s"] = ratio(lambda d: sum(d[h]["wall_s"] for h in fast.breit.HOLES))
    stages["hole_seed_s"] = ratio(
        lambda d: sum(d[h]["warmup"]["wall_s"] for h in fast.breit.HOLES)
    )
    elapsed = timing.ratio([r["external"]["wall_s"] for r in runs])
    return dict(
        controlled=controlled,
        external=elapsed,
        maximum=maximum,
        worker_sum=stages,
        cpu=timing.ratio(
            [r["external"]["user_s"] + r["external"]["system_s"] for r in runs]
        ),
        tenfold=controlled and min(elapsed["forward"], elapsed["reverse"]) >= 10,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path)
    a = ap.parse_args()
    path = fast.HERE / "fast.json"
    if a.raw:
        results = collect(a.raw)
        results["summary"] = summarize(results)
        path.write_text(
            json.dumps(results, separators=(",", ":"), allow_nan=False) + "\n"
        )
    current = compare.read(path)
    summary = summarize(current)
    if current["summary"] != summary:
        raise ValueError("invalid summary")
    print(summary)
