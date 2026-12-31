"""Score fixed bright and weak roots against distinct experimental panels."""

import argparse
import json
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV as HA
from atomx.constants import HC_EV_NM
from docs.gw_feedback import radial
from docs.gw_p0 import ar, lines
from docs.nist_causal import gw_score
from scripts.experimental_sources import atomic

HERE = radial.HERE
ARCHIVE = HERE / "radial.json"
FROZEN_SHA = "ab44b90f030c42d4decf6941e68bc2cf54c55732e0257b923198ae8a58cccb23"
# Table II of PPPL-2614. All Heβ1 entries, including the other laboratories.
HE_BETA = (
    (18, 3.36551, 35, "PLT"),
    (19, 3.00860, 37, "ref.10"),
    (21, 2.44551, 35, "PLT"),
    (23, 2.02627, 60, "PLT"),
    (26, 1.57314, 25, "ref.11"),
)
# Chantler et al. (2014), Table 2. Include every measured J=1 transition
# to n=2 of Z=19,21,23,24,36. Columns are #, Z, line, E, sigma, E−Artemyev.
ADDITIONAL = (
    (16, 19, "w", 3511.4048, 0.4972, 0.9432),
    (17, 19, "w", 3510.5796, 0.1229, 0.1180),
    (19, 21, "w", 4315.5408, 0.1510, 0.1284),
    (26, 23, "w", 5204.3904, 1.0923, -0.7749),
    (27, 23, "w", 5205.5922, 0.5464, 0.4269),
    (28, 23, "w", 5205.2644, 0.2082, 0.0991),
    (29, 23, "w", 5205.1000, 0.14, -0.0653),
    (31, 23, "y", 5180.2200, 0.17, -0.1064),
    (33, 24, "w", 5682.6562, 0.5209, 0.5878),
    (34, 24, "w", 5682.3176, 0.3978, 0.2492),
    (48, 36, "w", 13113.8, 1.2, -0.6705),
    (49, 36, "w", 13115.45, 0.3, 0.9795),
    (50, 36, "w", 13114.78, 0.71, 0.3095),
    (51, 36, "w", 13114.68, 0.36, 0.2095),
    (54, 36, "y", 13026.8, 0.30, 0.6835),
    (55, 36, "y", 13026.3, 0.71, 0.1835),
    (56, 36, "y", 13026.29, 0.36, 0.1735),
)
REFS = {
    "development": "../gw_p0/lines.json",
    "L1845": "https://doi.org/10.1088/0022-3700/2/7/310",
    "He_beta": "https://www.osti.gov/servlets/purl/6321058#page=22",
    "He_beta_pdf_sha256": "2f389d6ec2ced7f3fa09146d667d090b4fbacd46f1ba694eb981d1f2a527389e",
    "He_alpha": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912845#page=9",
    "He_alpha_Kr": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912845#page=10",
    "Ni_JET": "https://journals.aps.org/pra/pdf/10.1103/ynpq-nhq6#page=14",
}


def _summary(panel):
    """First average absolute deviations per line, then average distinct lines."""
    out = {}
    groups = sorted(set((r["z"], r["line"]) for r in panel))
    for k in panel[0]["error_eV"]:
        values = [abs(r["error_eV"][k]) for r in panel]
        inside = sum(
            v <= r["unc_eV"]
            for r, v in zip(panel, values, strict=True)
            if r["unc_eV"] is not None
        )
        line_errors = [
            np.mean(
                [
                    x
                    for r, x in zip(panel, values, strict=True)
                    if (r["z"], r["line"]) == g
                ]
            )
            for g in groups
        ]
        out[k] = dict(
            equal_line_mae_eV=float(np.mean(line_errors)),
            per_record_mae_eV=float(np.mean(values)),
            inside=int(inside),
        )
    return out


def _check_benchmark(bench):
    rows = bench["cases"]
    if [r["fused"] for r in rows] != [False, True, True, False]:
        raise ValueError("changed ABBA benchmark")
    if any(
        tuple(r["mesh"]) != radial.CYCLE
        or not r["residual_p"]
        or r["projected"] != rows[0]["projected"]
        for r in rows
    ):
        raise ValueError("changed benchmark basis")
    error = max(
        float(np.max(abs(np.array(v) - rows[0]["stages"][stage][k])))
        for r in rows
        for stage, data in r["stages"].items()
        for k, v in data.items()
        if k != "residual"
    )
    passed = all(max(r["loads"]) < 16 and r["cpu"] / r["seconds"] > 0.95 for r in rows)
    if error != bench["max_error"] or error >= 1e-9 or passed != bench["guard"]:
        raise ValueError("changed benchmark error or guard")


def _check(raw):
    _check_benchmark(raw["bench"])
    for tag, jobs in radial.PANELS.items():
        panel = raw[tag]
        if panel["tag"] != tag or [tuple(r["mesh"]) for r in panel["cases"]] != jobs:
            raise ValueError("changed jobs")
        for row in panel["cases"]:
            if not row["fused"] or row["residual_p"] == tag.startswith("free_"):
                raise ValueError("changed representation")
            for t in row["stages"].values():
                if (
                    not t["residual"] < 1e-7
                    or np.any(np.diff(t["omega"]) <= 0)
                    or any(t["strength"][j] <= t["strength"][j - 1] for j in (1, 3))
                ):
                    raise ArithmeticError("identity or residual")
                np.testing.assert_allclose(
                    np.array(t["upper"]) - t["ground"], t["omega"], atol=1e-12, rtol=0
                )
    # The unanchored variant was run before scoring Ni and Kr. Newly computed
    # clocks are different, so compare the full radial and physical identity.
    frozen = json.loads((HERE / "radial_frozen.json").read_bytes())
    if ar.xes.digest(HERE / "radial_frozen.json") != FROZEN_SHA:
        raise ValueError("pre-score sample drift")
    for r, b in zip(raw["free_new"]["cases"], frozen["cases"], strict=True):
        for k in (
            "mesh",
            "A",
            "mass_me",
            "parent",
            "projected",
            "profile",
            "discarded",
            "stages",
        ):
            if r[k] != b[k]:
                raise ValueError(f"frozen projection mismatch in {k}")


def score(raw):
    _check(raw)
    old = json.loads((ar.HERE / "ar.json").read_bytes())
    targets = lines.table()
    if targets != json.loads((ar.HERE / "lines.json").read_bytes()):
        raise ValueError("previous experimental protocol changed")
    observed = gw_score.observed()
    if observed[18][1]["upper"] != "018017.000013":
        raise ValueError("Ar 3p identity")
    baseline = {r["mesh"][0]: r for r in old["cases"] if r["mesh"][1:] == [5, 14]}
    new, free = (
        {r["mesh"][0]: r for tag in ("base", "new") for r in raw[prefix + tag]["cases"]}
        for prefix in ("", "free_")
    )
    for z, prev in baseline.items():
        if not prev["spinors"] == new[z]["parent"] == free[z]["parent"]:
            raise ValueError("parent orbital mismatch")
        for name in ("mass_me", "profile", "A"):
            if not prev[name] == new[z][name] == free[z][name]:
                raise ValueError("nuclear model mismatch")

    def observations(z, line, idx, target, u, *, reference, comparator=None):
        methods = {
            "dc": new[z]["stages"]["dc"],
            "free": free[z]["stages"]["qed"],
            "anchored": new[z]["stages"]["qed"],
        }
        if z in baseline:
            methods["previous"] = baseline[z]["stages"]["qed"]
        energies = {k: t["omega"][idx] * HA for k, t in methods.items()}
        if comparator is not None:
            energies["artemyev"] = comparator
        return dict(
            z=z,
            line=line,
            index=idx,
            target_eV=target,
            unc_eV=u,
            reference=reference,
            energy_eV=energies,
            error_eV={k: e - target for k, e in energies.items()},
            strength={k: t["strength"][idx] for k, t in methods.items()},
        )

    development = []
    for r in targets["development"]:
        p = observations(
            r["z"],
            f"{r['n']}p",
            2 * r["n"] - 3,
            r["target"],
            r["u"],
            reference=r["ref"],
        )
        source = observed[r["z"]][r["n"] - 2]
        p["upper_id"] = source["upper"]
        p["lower_id"] = source["lower"]
        if r["error_f"]:
            recommended = float(source["recommended_f"])
            p["error_f"] = {k: v - recommended for k, v in p["strength"].items()}
        development.append(p)
    ti_fe = [
        observations(
            r["z"],
            r["line"],
            int(r["line"] == "w"),
            r["target"],
            r["u"],
            reference=r["number"],
            comparator=r["computed_eV"]["artemyev"],
        )
        for r in targets["new"]
    ]
    extra = [
        observations(
            z, line, int(line == "w"), e, u, reference=number, comparator=e - de
        )
        for number, z, line, e, u, de in ADDITIONAL
    ]
    # Avoid mixing the old labels with new independent-element records.
    beta = []
    for z, w, ppm, ref in HE_BETA:
        e = HC_EV_NM / (w / 10)
        r = observations(z, "3p", 3, e, e * ppm * 1e-6, reference=ref)
        r["wavelength_A"] = w
        r["ppm"] = ppm
        if "previous" in r["error_eV"]:
            r["previous_when_available"] = {
                k: r[k].pop("previous") for k in ("energy_eV", "error_eV", "strength")
            }
        beta.append(r)
    panels = dict(
        development=development,
        ti_fe=ti_fe,
        additional=extra,
        kr=[r for r in extra if r["z"] == 36],
        beta=beta,
    )
    summary = {k: _summary(v) for k, v in panels.items()}
    for k, s in summary["development"].items():
        s["mae_f"] = float(
            np.mean([abs(r["error_f"][k]) for r in development if "error_f" in r])
        )
    # Ni w is a calibrant in Botz et al. Compare only the earlier JET value
    # tabulated there. Its 5 eV uncertainty precludes a precision claim.
    panels["jet"] = observations(
        28, "w", 1, 7805.0, 5.0, reference="Botz et al., Table II ref. 9"
    )
    return dict(panels=panels, summary=summary, references=REFS)


def sources():
    paths = [
        Path(__file__).resolve(),
        Path(lines.__file__).resolve(),
        Path(gw_score.__file__).resolve(),
        Path(atomic.__file__).resolve(),
        atomic.FACTS,
        ar.HERE / "lines.json",
        ar.HERE / "ar.json",
        HERE / "radial_frozen.json",
    ]
    return {
        str(p.relative_to(ar.xes.ROOT)): ar.xes.digest(p) for p in paths
    } | radial.sources()


def pack(path):
    raw = {}
    src = radial.sources()
    for tag in (*radial.PANELS, "bench"):
        report = json.loads((path / f"{tag}.json").read_bytes())
        if report.pop("sources") != src:
            raise ValueError(f"source drift in {tag}")
        raw[tag] = report
    return dict(sources=sources(), raw=raw, results=score(raw))


def replay():
    d = json.loads(ARCHIVE.read_bytes())
    if d["sources"] != sources() or score(d["raw"]) != d["results"]:
        raise ValueError("source or score drift")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path)
    p.add_argument("--output", type=Path, default=ARCHIVE)
    args = p.parse_args()
    if args.pack:
        d = pack(args.pack)
        args.output.write_text(json.dumps(d, allow_nan=False) + "\n")
    else:
        d = replay()
    print(json.dumps(d["results"]["summary"], indent=2))
