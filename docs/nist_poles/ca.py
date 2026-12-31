"""Assemble all photons after replacing Ca open terms at both endpoints."""

import argparse
import hashlib
import json
import os
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.nist_dynamics import ca
from docs.nist_poles import ca_decay, ca_states

OUT = Path(__file__).with_suffix(".json")
OLD = Path(ca.__file__).with_suffix(".json")


def sources():
    me = Path(__file__).resolve()
    return ca_decay.sources() | {
        str(me.relative_to(ca.old.sat.ca.xes.ROOT)): hashlib.sha256(
            me.read_bytes()
        ).hexdigest()
    }


def evaluate(n, folder, channels):
    """Use only own trusted run's ephemeral intermediates from a private folder."""
    s = {h: ca_states.get(folder, n, h) for h in (*ca.old.LABELS, "neutral")}
    mats = {}
    for h in ca.HOLES:
        data = (folder / f"channel-{n}-{h}").read_bytes()
        if hashlib.sha256(data).hexdigest() != channels[f"{n}-{h}"]["sha256"]:
            raise ValueError("channel identity drift")
        mats[h] = pickle.loads(data)
    systems = {}
    for name, grid, tag, d in (
        ("native_2", "native", "moving", 2),
        ("native_3", "native", "moving", 3),
        ("refined_2", "refined", "moving", 2),
        ("refined_3", "refined", "moving", 3),
        ("fixed", "refined", "fixed", 3),
    ):
        systems[name] = ca.corrected(s, d, {h: mats[h][grid][tag, d] for h in ca.HOLES})
    if n == 200:
        systems["outer"] = ca.corrected(
            s,
            3,
            {
                h: mats[h]["outer" if h in ("M2", "M3") else "refined"]["moving", 3]
                for h in ca.HOLES
            },
        )
    c = {k: v for state in s.values() for k, v in state["blocks"].items()}
    idx = {k: ca.lt.expand(v["signatures"]) for k, v in c.items()}
    rates = {name: {} for name in systems}
    errors = []
    for a in ca.old.UPPER:
        for b in c:
            branches, err = ca.old.transition(a, b, c, idx, systems, s["K"]["ws"])
            errors.extend(err.values())
            for (name, mode), d in branches.items():
                rates[name][a, b, mode] = d
    beta = ca.EV * (
        sum(s["K"]["info"]["ledger_Ha"].values())
        - sum(sum(s[h]["info"]["ledger_Ha"].values()) for h in ("M2", "M3")) / 2
    )
    summary = {}
    for name, level in systems.items():
        if len(rates[name]) != 217:
            raise ArithmeticError("photon coverage")
        row = ca.old.spectrum(level, rates[name], "full", beta)
        if n == 200 and name == "refined_3":
            row.update(ca.diagnostic(level, rates[name]))
        summary[name] = row
    summary["previous_3"] = json.loads(OLD.read_bytes())["cases"][str(n)]["spectra"][
        "refined_3"
    ]
    return dict(
        spectra=summary,
        max_radial_error=max(errors),
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def replay(data):
    if (
        data["sources"] != sources()
        or data["states"]["sources"] != ca_states.sources()
        or data["decay"]["sources"] != ca_decay.sources()
    ):
        raise ValueError("source drift")
    old = json.loads(OLD.read_bytes())
    counts = {}
    for n in ("160", "200"):
        row = data["cases"][n]["spectra"]
        if row["previous_3"] != old["cases"][n]["spectra"]["refined_3"]:
            raise ValueError("changed static comparison")
        counts[n] = {}
        for h in ca.HOLES:
            terms = data["decay"]["channels"][f"{n}-{h}"]["refined"]["records"]["3"]
            tally = {
                k: sum(v[k] for v in terms.values())
                for k in ("active", "new", "lost", "edge")
            }
            counts[n][h] = dict(
                parents=sum(len(v["energy_Ha"]) for v in terms.values()), **tally
            )
            if any(v["moving"]["width_min_eV"] < -1e-10 for v in terms.values()):
                raise ValueError("noncausal weights")
        for tag, v in row.items():
            q = ca.previous.indicators(v)
            if not (
                0 < q["fluorescence"] < 1
                and min(q["width2"], q["width3"]) > 0
                and np.isfinite(list(q.values())).all()
                and v["sylvester_relative"] < 1e-8
            ):
                raise ValueError(f"invalid spectrum {tag}")
    result = ca.validation(data["cases"], ca.baseline())
    rows = data["cases"]["200"]["spectra"]
    outer = ca.previous.shifts(rows["outer"], rows["refined_3"])
    return dict(
        **result,
        counts=counts,
        outer_changes=outer,
        outer_pass=ca.previous.changes_ok(outer, 0.01, 0.001),
    )


def run(folder):
    start = perf_counter()
    cpu = sum(os.times()[:4])
    src = sources()
    states = json.loads((folder / "states.json").read_bytes())
    decay = json.loads((folder / "channels.json").read_bytes())
    with ProcessPoolExecutor(2) as pool:
        jobs = {
            n: pool.submit(evaluate, n, folder, decay["channels"]) for n in (160, 200)
        }
        cases = {str(n): v.result() for n, v in jobs.items()}
    data = dict(
        sources=src,
        states=states,
        decay=decay,
        cases=cases,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu,
    )
    data["report"] = replay(data)
    OUT.write_text(
        json.dumps(data, allow_nan=False, default=ca.old._scalar, separators=(",", ":"))
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    args = p.parse_args()
    if args.folder:
        run(args.folder)
    data = json.loads(OUT.read_bytes())
    if replay(data) != data["report"]:
        raise ValueError("report drift")
    for name, row in data["cases"]["200"]["spectra"].items():
        print(name, ca.previous.indicators(row), row["lifetime_fs"])
    print(data["report"]["checks"], data["report"]["counts"]["200"])
