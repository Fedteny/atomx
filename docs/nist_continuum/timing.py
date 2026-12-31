"""Recheck the neutral and double-virtual speed experiment, including both orders."""

import argparse
import json
import math
from pathlib import Path

from docs.nist_continuum import fast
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
        verification=read("check"),
        runs=[read(j) for j in fast.ORDER],
    )


def summarize(data):
    if data["sources"] != sources():
        raise ValueError("changed sources")
    runs = data["runs"]
    validation = data["verification"]
    checks = validation["checks"]
    if checks.keys() != xes.PANEL.keys():
        raise ValueError("missing neutral")
    for job, r in zip(("check", *fast.ORDER), [validation, *runs], strict=True):
        cost = r["external"]
        if (
            r["job"] != job
            or r["workers"] != 4
            or r["affinity"] != [16, 17, 18, 19]
            or len(r["load1"]) != 2
            or not all(0 <= x < math.inf for x in r["load1"])
            or not all(0 < x < math.inf for x in cost.values())
            or not 0 < r["pipeline_s"] <= cost["wall_s"] + 0.005
            or cost["peak_KiB"] > 2 * 1024**2
        ):
            raise ValueError("invalid execution")
    matched = timing.matched(compare.read(fast.old.HERE / "retest.json")["match"])
    for d in checks.values():
        if (
            set(d["field_Ha"]) != {str(k) for k in range(-12, 12) if k}
            or not all(0 <= x < 1e-9 for x in d["field_Ha"].values())
            or not 0 <= d["gram"] < 1e-7
            or len(d["runs"]) != 4
        ):
            raise ValueError("wrong Fock field")
        for job in d["runs"]:
            t = job["particle_Ha"]
            if (
                set(t) != set(fast.LABELS)
                or not 0 < job["wall_s"] <= validation["pipeline_s"]
                or not all(
                    abs(x - d["runs"][0]["particle_Ha"][k]) < 1e-10
                    for k, x in t.items()
                )
            ):
                raise ValueError("wrong particle contraction")
    for r in runs:
        if fast.old.score(r["states"]) != r["report"]:
            raise ValueError("changed experimental comparison")
        for n, d in r["states"].items():
            q = d["neutral"]
            if (
                q["spinor_sha256"] != checks[n]["spinor_sha256"]
                or not 0 < q["seed_s"] < q["scf_s"]
                or not 0 < q["poles_s"] < q["wall_s"] <= r["pipeline_s"]
                or not 0 < q["scf_s"] + q["poles_s"] <= q["wall_s"]
                or not 0 < q["iterations"] <= 160
            ):
                raise ValueError("different neutral")
            for h in fast.breit.HOLES:
                hole = d[h]
                s = hole["state"]
                if (
                    s["spinor_sha256"] != matched[n][h]["projected"]["spinor_sha256"]
                    or not 0
                    < hole["warmup"]["wall_s"]
                    < hole["wall_s"]
                    <= r["pipeline_s"]
                    or not 0 < hole["warmup"]["iterations"] <= 160
                    or not 0 < s["iterations"] <= 160
                    or not 0 <= s["residual"] <= 1e-10
                ):
                    raise ValueError("different hole")
    ok = all(t < 8 for r in runs for t in r["load1"])
    elapsed = timing.ratio([r["external"]["wall_s"] for r in runs])
    stages = {
        k: timing.ratio(
            [sum(d["neutral"][k] for d in r["states"].values()) for r in runs]
        )
        for k in ("scf_s", "poles_s", "wall_s")
    }
    return dict(
        controlled=ok,
        external=elapsed,
        neutral_worker_sum=stages,
        pair_worker_sum=timing.ratio(
            [sum(d["runs"][j]["wall_s"] for d in checks.values()) for j in range(4)]
        ),
        cpu=timing.ratio(
            [r["external"]["user_s"] + r["external"]["system_s"] for r in runs]
        ),
        tenfold=ok and min(elapsed["forward"], elapsed["reverse"]) >= 10,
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
