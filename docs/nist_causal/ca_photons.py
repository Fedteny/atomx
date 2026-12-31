"""Assemble Ca photons from the two-ended symmetric on-shell reduction."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from docs.nist_causal import ca_channels as hub
from docs.nist_causal import ca_reduction as reduction
from docs.nist_dynamics import ca
from docs.nist_poles import ca_states


def sources():
    me = Path(__file__).resolve()
    return reduction.sources() | {str(me.relative_to(hub.ROOT)): hub.digest(me)}


def assemble(states, depth, parts):
    """Check subtraction of each old shift in CSF order, before any rotations."""
    levels = ca.corrected(states, depth, parts)
    probes = {}
    zero = sum(states["K"]["info"]["ledger_Ha"].values())
    for h in parts:
        for name, (delta, gamma) in parts[h].items():
            e, v, g = levels[name]
            b = states[h]["blocks"][name]
            n = len(e)
            labels = b["labels"][:n]
            add = {}
            for label in set(labels):
                ledger = states[label]["info"]["ledger_Ha"]
                if set(ledger) != {
                    "DF",
                    "finite_Breit",
                    "SE",
                    "VP",
                    "WK",
                    "nms",
                    "sms",
                }:
                    raise ValueError("full correlation audit needed for changed ledger")
                add[label] = ca.EV * sum(x for key, x in ledger.items() if key != "DF")
            bare = b["H"][:n, :n] + np.diag([add[k] for k in labels])
            origin = states[h]["info"]["ledger_Ha"]["DF"]
            rebuilt = (v * (e - (origin - zero) * ca.EV)) @ v.T
            err_abs = np.max(abs(rebuilt - bare - delta))
            err_width = np.max(abs(g - v.T @ gamma @ v))
            if max(err_abs, err_width) > 1e-8:
                raise ArithmeticError("double counting")
            probes[name] = dict(ledger_error_eV=err_abs, width_error_eV=err_width)
    return levels, probes


def evaluate(folder, n, rows):
    timer = hub.clock()
    states = {h: ca_states.get(folder, n, h) for h in (*ca.old.LABELS, "neutral")}
    payload = {
        h: hub.load(folder, f"parts-{n}-{h}", rows[f"{n}-{h}"]["sha256"])
        for h in ca.HOLES
    }
    tasks = [(f"{g}_{d}", g, d, "both") for g in ("refined", "native") for d in (3, 2)]
    tasks.extend(
        [
            ("previous_3", "refined", 3, "restricted_open"),
            ("restricted", "refined", 3, "restricted_both"),
            ("completed_open", "refined", 3, "open"),
        ]
    )
    if n == 200:
        tasks.append(("outer", "outer", 3, "both"))
    systems = {}
    audits = {}
    for tag, grid, d, method in tasks:
        terms = {
            h: payload[h][
                "refined" if grid == "outer" and h not in ("M2", "M3") else grid,
                d,
                method,
            ]
            for h in ca.HOLES
        }
        systems[tag], audits[tag] = assemble(states, d, terms)
    c = {k: v for state in states.values() for k, v in state["blocks"].items()}
    indices = {k: ca.lt.expand(v["signatures"]) for k, v in c.items()}
    errors = []
    rates = {tag: {} for tag in systems}
    for a in ca.old.UPPER:
        for b in c:
            branches, err = ca.old.transition(
                a, b, c, indices, systems, states["K"]["ws"]
            )
            errors.extend(err.values())
            for (name, mode), mat in branches.items():
                rates[name][a, b, mode] = mat
    beta = ca.EV * (
        sum(states["K"]["info"]["ledger_Ha"].values())
        - sum(sum(states[h]["info"]["ledger_Ha"].values()) for h in ("M2", "M3")) / 2
    )
    spectra = {}
    for tag, levels in systems.items():
        if len(rates[tag]) != 217:
            raise ArithmeticError("wrong radiative partition")
        s = ca.old.spectrum(levels, rates[tag], "full", beta)
        if n == 200 and tag == "refined_3":
            s.update(ca.diagnostic(levels, rates[tag]))
        spectra[tag] = s
        print(n, tag, ca.previous.indicators(s), flush=True)
    return dict(
        spectra=spectra, audits=audits, radial_error=max(errors), **hub.timings(*timer)
    )


def run(folder):
    timer = hub.clock()
    src = sources()
    d = json.loads((folder / "parts.json").read_bytes())
    if d["sources"] != reduction.sources():
        raise ValueError("wrong reduction provenance")
    with ProcessPoolExecutor(2) as pool:
        jobs = {
            str(n): pool.submit(evaluate, folder, n, d["parts"]) for n in (200, 160)
        }
        out = {k: j.result() for k, j in jobs.items()}
    if sources() != src:
        raise ValueError("source drift")
    data = dict(
        sources=src,
        cases=out,
        parts_sha256=hub.digest(folder / "parts.json"),
        **hub.timings(*timer),
    )
    (folder / "photons.json").write_text(
        json.dumps(data, default=ca.old._scalar, allow_nan=False)
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
