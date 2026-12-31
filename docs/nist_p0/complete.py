"""Energy-untruncated positive-branch check on the same stored neutral problem."""

import argparse
import json
import resource
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from docs.nist_p0 import kl

SPACES = {"unclipped": (200, 11), "previous_l": (200, 10), "previous_ns": (160, 11)}


def calculate(name, ns, base):
    before = kl.sources()
    start = time.perf_counter()
    r = kl.neutral(name, ns)
    raw = kl.breit.spinor_hash(r.orbitals_by_subshell())
    anchor = base["cases"][name][str(ns)]
    if (
        raw != anchor["spinor_sha256"]
        or r.orbital_energies != anchor["eps_Ha"]
        or r.total_energy != anchor["energy_Ha"]
    ):
        raise ValueError("reference drift")
    out = {}
    for key, (n, l) in SPACES.items():
        if ns != n:
            continue
        poles, counts, gram = kl.se.removal_poles(
            r, kl.LABELS.values(), lmax=l, ceiling=np.finfo(float).max
        )
        out[key] = dict(
            spinor_sha256=raw,
            counts={str(k): v for k, v in counts.items()},
            gram=gram,
            terms_Ha={k: asdict(poles[label]) for k, label in kl.LABELS.items()},
        )
        print(
            name,
            key,
            time.perf_counter() - start,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
    if before != kl.sources():
        raise ValueError("source drift")
    return dict(models=out, sources=before, driver=kl.xes.digest(Path(__file__)))


def collect(folder, base):
    cases = {}
    sources = kl.sources()
    driver = kl.xes.digest(Path(__file__))
    for name in kl.xes.PANEL:
        rows = {}
        for ns in (160, 200):
            record = json.loads((folder / f"{name}{ns}.json").read_bytes())
            if (
                record["sources"] != sources
                or record["driver"] != driver
                or set(record["models"])
                != {k for k, (n, l) in SPACES.items() if n == ns}
            ):
                raise ValueError("different calculation")
            rows.update(record["models"])
        cases[name] = rows
    return validate(
        dict(
            driver=driver,
            sources=sources,
            spaces={k: list(v) for k, v in SPACES.items()},
            cases=cases,
        ),
        base,
    )


def validate(out, base):
    if (
        out["driver"] != kl.xes.digest(Path(__file__))
        or out["sources"] != kl.sources()
        or out["spaces"] != {k: list(v) for k, v in SPACES.items()}
        or set(out["cases"]) != set(kl.xes.PANEL)
    ):
        raise ValueError("untruncated panel drift")
    for name, rows in out["cases"].items():
        if set(rows) != set(SPACES):
            raise ValueError("missing control")
        for key, d in rows.items():
            n, l = SPACES[key]
            anchor = base["cases"][name][str(n)]
            if (
                d["spinor_sha256"] != anchor["spinor_sha256"]
                or not d["gram"] < 1e-7
                or set(d["counts"]) != {str(k) for k in range(-l - 1, l + 1) if k}
                or min(d["counts"].values()) <= n // 2
                or set(d["terms_Ha"]) != set(kl.LABELS)
            ):
                raise ValueError("reference or virtual basis drift")
            for v in d["terms_Ha"].values():
                p = kl.se.Pole(**v)
                if (
                    not np.isfinite(list(v.values())).all()
                    or p.width < 0
                    or p.particle > 0
                    or p.scalar < 0
                    or p.closed < p.scalar - 1e-10
                ):
                    raise ValueError("invalid self-energy")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--case", choices=kl.xes.PANEL)
    ap.add_argument("--ns", type=int, choices=(160, 200))
    ap.add_argument("--collect", type=Path)
    a = ap.parse_args()
    base = kl.validate(json.loads((kl.HERE / "kl.json").read_bytes()))
    if a.collect:
        data = collect(a.folder, base)
        path = a.collect
    elif a.case and a.ns:
        data = calculate(a.case, a.ns, base)
        path = a.folder / f"{a.case}{a.ns}.json"
    else:
        ap.error("use --collect or both --case and --ns")
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
