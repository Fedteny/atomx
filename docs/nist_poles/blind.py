"""Predict KL energies of two 4f14 parents before importing line data.

The Shabaev model operator acts on s,p,d only. The 4f shells enter the
Coulomb, Breit, recoil and vacuum polarization terms. No vertex increment.
"""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from docs.nist_dynamics import heavy
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
RAW = HERE / "blind.json"
PANEL = {
    "Yb": (70, 174, run.XE + " 4f14 6s2"),
    "Hg": (80, 202, run.XE + " 4f14 5d10 6s2"),
}


def sources():
    return heavy.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in map(lambda s: Path(s).resolve(), (__file__, heavy.__file__))
    }


@contextmanager
def _extension(registry):
    """Extend the archived driver's lookup in a private single-threaded process."""
    if PANEL.keys() & registry.keys():
        raise ValueError("panel already known")
    registry.update(PANEL)
    try:
        yield
    finally:
        for key in PANEL:
            del registry[key]


def worker(job):
    with _extension(run.NEW):
        return heavy.worker(job)


def replay(data):
    if (
        data["sources"] != sources()
        or data["inputs"] != {k: list(v) for k, v in PANEL.items()}
        or data["cases"].keys() != PANEL.keys()
    ):
        raise ValueError("prediction inputs changed")
    out = {}
    for n, d in data["cases"].items():
        if set(d) != set(heavy.LEGS):
            raise ValueError("incomplete")
        failures = {h: v["failure"] for h, v in d.items() if "failure" in v}
        if failures:
            out[n] = dict(failures=failures)
            continue
        z, m, c = PANEL[n]
        neutral = d["neutral"]
        for v in d.values():
            hold.state(v, m)
            if (
                v["nucleus"] != neutral["nucleus"]
                or not 0 <= v["equation"] <= 1e-10
                or not 0 <= v["max_same_kappa_overlap"] < 1e-7
                or not 0 < v["peak_KiB"] < 3 * 1024**2
            ):
                raise ValueError("state or budget drift")
        if (
            neutral["eps_Ha"].keys() != {s.label for s in heavy.kl.ke._parent(z, c)}
            or set(map(int, neutral["counts"])) != set(range(-12, 12)) - {0}
            or not 0 <= neutral["gram"] < 1e-7
        ):
            raise ValueError("positive branch drift")
        with _extension(run.ALL):
            bare = hold.holes(n, {h: d[h] for h in heavy.kl.LABELS})
        corr = compare.parts(neutral)["beyond_spherical"]
        out[n] = dict(
            bare_eV=bare,
            pole_increment_eV=corr,
            prediction_eV=compare.combine(bare, corr),
        )
    return out


if __name__ == "__main__":
    start = perf_counter()
    cases = {n: {} for n in PANEL}
    before = sources()
    tasks = [(n, h) for h in heavy.LEGS for n in reversed(PANEL)]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        for (n, h), row in zip(tasks, pool.map(worker, tasks), strict=True):
            cases[n][h] = row
            print(
                n,
                h,
                row.get("failure", row.get("iterations")),
                row["wall_s"],
                flush=True,
            )
    data = dict(
        sources=before,
        cases=cases,
        inputs={k: list(v) for k, v in PANEL.items()},
        wall_s=perf_counter() - start,
    )
    data["report"] = replay(data)
    RAW.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")
    print(data["report"])
