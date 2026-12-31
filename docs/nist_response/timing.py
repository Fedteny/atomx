"""Recheck the recorded ABBA runs against the frozen neutral and vacancy ledgers."""

import argparse
import json
from math import isfinite
from pathlib import Path

from docs.nist_p0 import compare
from docs.nist_response import fast
from docs.nist_spin import breit, qed
from docs.non_xas import xes

VACANCIES = fast.HERE.parent / "nist_next" / "speed.json"
ORDER = ("a1-prior", "b1-compact", "b2-compact", "a2-prior")
MODES = tuple(job.split("-")[1] for job in ORDER)


def sources():
    return fast.sources() | {
        "docs/nist_response/timing.py": xes.digest(Path(__file__)),
        "docs/nist_next/speed.json": xes.digest(VACANCIES),
    }


def collect(folder):
    frozen = fast.sources()

    def read(job, action):
        p = folder / job
        row = compare.read(p.with_suffix(".json"))
        if row.pop("sources") != frozen or row["action"] != action:
            raise ValueError("mismatched source or run")
        return row

    def measured(job, action):
        row = read("measured/" + job, action)
        raw = (folder / "measured" / f"{job}.time").read_text().split()
        keys = ["wall_s", "user_s", "system_s", "max_rss_KiB"]
        row["external"] = dict(zip(keys, map(float, raw), strict=True))
        return row

    refs = {}
    for n in xes.PANEL:
        row = read(n, n)["result"]
        if row.pop("sources") != frozen or row["name"] != n:
            raise ValueError("mismatched verification")
        refs[n] = row
    return dict(
        sources=sources(),
        reference=refs,
        pairs=measured("pairs", "pairs"),
        abba=[measured(j, a) for j, a in zip(ORDER, MODES, strict=True)],
    )


def check_run(run, a):
    if (
        run["action"] != a
        or len(run["load1"]) != 2
        or not all(0 <= x < 8 for x in run["load1"])
        or not all(isfinite(x) and x > 0 for x in run["external"].values())
        or not 0 < run["pipeline_s"] <= run["external"]["wall_s"] + 0.005
    ):
        raise ValueError("invalid timing or load")


def check_references(refs, old, holes):
    if refs.keys() != xes.PANEL.keys():
        raise ValueError("incomplete verification")
    for n, ref in refs.items():
        if (
            ref["name"] != n
            or ref["prior"] != old[n]["unclipped"]["spinor_sha256"]
            or not 0 <= ref["energy_delta_Ha"] < 1e-8
            or ref["orbitals"].keys() != holes[n]["120"]["K"]["occupation"].keys()
            or not all(
                0 <= row["distance"] < 1e-7 and 0 <= row["delta_Ha"] < 1e-8
                for row in ref["orbitals"].values()
            )
        ):
            raise ValueError("changed neutral orbitals")


def stationary(row):
    return 0 <= row["residual"] <= 1e-9 and 0 <= row["update"] <= 1e-8


def verify(out, mode, data, old, holes, frozen, direct):
    if (
        out["states"].keys() != xes.PANEL.keys()
        or out["predictions_eV"].keys() != xes.PANEL.keys()
    ):
        raise ValueError("incomplete panel")
    for n, state in out["states"].items():
        neutral = state["neutral"]
        if (
            neutral["spinor_sha256"] != data["reference"][n][mode]
            or not stationary(neutral)
            or set(state["holes"]) != set(breit.HOLES)
            or (
                mode == "compact"
                and not (
                    neutral["seed_ns"] == 80 and 0 <= neutral["max_overlap"] < 1e-7
                )
            )
        ):
            raise ValueError("changed neutral state")
        for h, d in state["holes"].items():
            if (
                d["spinor_sha256"] != holes[n]["holes"][h]["spinor_sha256"]
                or not stationary(d)
                or not 0 <= d["max_drift_Ha"] < 1e-8
            ):
                raise ValueError("changed vacancy state")
        base = old[n]["unclipped"]
        # Per-block counts were checked live by benchmark(). Replay the
        # archived components and open-channel counts independently.
        drift = fast.compare_poles(neutral | {"counts": base["counts"]}, base)
        if drift != neutral["max_drift_Ha"] or (mode == "prior" and drift):
            raise ValueError("changed self-energy")
        expected = compare.combine(
            frozen["previous"][n], compare.parts(neutral)["beyond_spherical"]
        )
        pred = out["predictions_eV"][n]
        diff = max(abs(v - frozen["unclipped"][n][k]) for k, v in expected.items())
        if (
            not 0 <= state["max_drift_eV"] < 1e-6
            or pred.keys() != expected.keys()
            or not all(abs(v - expected[k]) < 1e-8 for k, v in pred.items())
            or abs(diff - state["max_drift_eV"]) >= 1e-8
        ):
            raise ValueError("photon mismatch")
    if (out["errors_eV"], out["metrics"]) != compare.score(
        out["predictions_eV"], direct
    ):
        raise ValueError("incorrect experimental score")


def ratios(t):
    if not all(isfinite(x) and x > 0 for x in t):
        raise ValueError("invalid time")
    a, b, c, d = t
    return dict(seconds=t, forward=a / b, reverse=d / c, paired=(a + d) / (b + c))


def summarize(data):
    if data["sources"] != sources():
        raise ValueError("source drift")
    old = compare.read(compare.HERE / "complete.json")["cases"]
    holes = compare.read(qed.HERE / "qed.json")["cases"]
    frozen = compare.run()["energies_eV"]
    direct = {
        n: compare.old.doublet(*(row["lines"][k]["direct_eV"] for k in xes.LINES))
        for n, row in compare.read(xes.HERE / "nist.json").items()
        if n != "Ne"
    }
    check_references(data["reference"], old, holes)
    # Use the identical vacancy contraction order for binary identity.
    # The earlier QED ledger is a componentwise energy reference only.
    archive = compare.read(VACANCIES)[-1]["runs"][1]
    if archive["mode"] != "reuse":
        raise ValueError("wrong vacancy reference")
    holes = archive["result"]["stats"]
    check_run(data["pairs"], "pairs")
    kr = data["pairs"]["result"]
    if not 0 <= kr["gram"] < 1e-7:
        raise ValueError("Kr metric")
    for row, mode in zip(kr["runs"], MODES, strict=True):
        terms = old["Kr"]["unclipped"]["terms_Ha"]
        p = row["particle_Ha"]
        if (
            row["mode"] != mode
            or set(p) != set(fast.LABELS)
            or not all(
                abs(p[l] - terms[k]["particle"]) < 1e-10
                for k, l in fast.kl.LABELS.items()
            )
        ):
            raise ValueError("Kr pair sum")
    runs = data["abba"]
    for run, mode in zip(runs, MODES, strict=True):
        check_run(run, mode)
        verify(run["result"], mode, data, old, holes, frozen, direct)

    def stage(key):
        return ratios(
            [
                sum(s["neutral"][key] for s in run["result"]["states"].values())
                for run in runs
            ]
        )

    return dict(
        end_to_end=ratios([run["external"]["wall_s"] for run in runs]),
        cpu=ratios(
            [run["external"]["user_s"] + run["external"]["system_s"] for run in runs]
        ),
        scf_worker_sum=stage("scf_s"),
        poles_worker_sum=stage("poles_s"),
        kr_particle=ratios([d["wall_s"] for d in kr["runs"]]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path, default=fast.HERE / "fast.json")
    a = ap.parse_args()
    if a.input:
        data = collect(a.input)
        data["report"] = summarize(data)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    data = compare.read(a.output)
    if summarize(data) != data["report"]:
        raise ValueError("changed performance summary")
    print(json.dumps(data["report"], indent=2))
