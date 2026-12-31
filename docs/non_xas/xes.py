"""Closed-shell X-ray emission check. Supply NIST tab downloads to reimport."""

import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from atomx.config.jj_coupling import generate_jj_average
from atomx.constants import HARTREE_EV
from atomx.properties.transitions.k_emission import k_alpha_doublet

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_NE = "1s2 2s2 2p6"
_AR = _NE + " 3s2 3p6"
_ZN = _AR + " 3d10 4s2"
PANEL = {
    "Ne": (10, 20, _NE),
    "Mg": (12, 24, _NE + " 3s2"),
    "Ar": (18, 40, _AR),
    "Ca": (20, 40, _AR + " 4s2"),
    "Zn": (30, 64, _ZN),
    "Kr": (36, 84, _ZN + " 4p6"),
}
URL = "https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?download=tab&element={}&lower=&units=eV&upper="
LINES = ("KL2", "KL3")
GRIDS = (120, 160)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_table(directory):
    data = {}
    for name in PANEL:
        path = directory / f"{name}.tsv"
        raw = path.read_text().splitlines()
        header = raw[4].split("\t")
        if header[2:7] != [
            "Trans.",
            "Theory (eV)",
            "Unc. (eV)",
            "Direct (eV)",
            "Unc. (eV)",
        ] or header[-2:] != ["Blend", "Ref."]:
            raise ValueError("bad NIST energy columns")
        lines = {}
        for row in csv.reader(raw[5:], delimiter="\t"):
            if len(row) < 3 or row[2] not in LINES:
                continue
            if row[0] != name or row[2] in lines or len(row) != 13:
                raise ValueError("ambiguous KL line")
            values = list(map(float, row[3:7]))
            if not all(np.isfinite(x) and x > 0 for x in values):
                raise ValueError("bad KL energy or uncertainty")
            lines[row[2]] = dict(
                theory_eV=values[0],
                theory_unc_eV=values[1],
                direct_eV=values[2],
                direct_unc_eV=values[3],
                blend=row[11],
                ref=row[12],
            )
        if set(lines) != set(LINES):
            raise ValueError("incomplete KL pair")
        data[name] = dict(url=URL.format(name), sha256=digest(path), lines=lines)
    return data


def check_runs(runs):
    if set(runs) != set(PANEL):
        raise ValueError("incomplete element set")
    for name, grids in runs.items():
        z, mass, config = PANEL[name]
        if set(grids) != {str(n) for n in GRIDS}:
            raise ValueError("incomplete pair of radial grids")
        for ns, r in grids.items():
            if (r["Z"], r["config"], r["mass_number"], r["charge"], r["ns"]) != (
                z,
                config,
                mass,
                1,
                int(ns),
            ):
                raise ValueError("inconsistent state")
            parent, _ = generate_jj_average(config)
            for hole, source in (("K", "1s1/2"), ("L2", "2p1/2"), ("L3", "2p3/2")):
                state = r["states"][hole]
                nucleus = state["nucleus"]
                expected = {s.label: s.occupation - (s.label == source) for s in parent}
                if (
                    state["occupation"] != expected
                    or nucleus != r["states"]["K"]["nucleus"]
                    or nucleus["model"] != "fermi"
                    or nucleus["requested_mass_number"] != mass
                    or not 0 <= state["residual"] <= 1e-9
                    or not 0 <= state["update"] <= 1e-8
                    or not 0 <= state["max_same_kappa_overlap"] <= 1e-7
                    or set(state["terms_Ha"]) != {"DF", "Breit", "SE", "VP"}
                    or not abs(state["energy_Ha"] - sum(state["terms_Ha"].values()))
                    < 1e-9
                ):
                    raise ValueError("invalid hole state or energy ledger")
            for key in LINES:
                item = r["lines"][key]
                if not (0 < item["rate_per_s"] < np.inf and item["photon_eV"] > 0):
                    raise ValueError("invalid radiative data")
                expected_terms = {
                    q: (v - r["states"][key[1:]]["terms_Ha"][q]) * HARTREE_EV
                    for q, v in r["states"]["K"]["terms_Ha"].items()
                }
                if item["terms_eV"] != expected_terms:
                    raise ValueError("invalid transition contributions")
                delta = (
                    r["states"]["K"]["energy_Ha"] - r["states"][key[1:]]["energy_Ha"]
                )

                np.testing.assert_allclose(
                    item["photon_eV"], delta * HARTREE_EV, rtol=0, atol=1e-8
                )
                np.testing.assert_allclose(
                    item["photon_eV"], sum(item["terms_eV"].values()), rtol=0, atol=1e-8
                )
            rates = [r["lines"][key]["rate_per_s"] for key in LINES]
            np.testing.assert_allclose(
                r["kl3_fraction"], rates[1] / sum(rates), rtol=1e-14
            )
            split = r["lines"]["KL3"]["photon_eV"] - r["lines"]["KL2"]["photon_eV"]
            np.testing.assert_allclose(r["splitting_eV"], split, rtol=0, atol=1e-8)


def summarize(runs, ref):
    check_runs(runs)
    shifts = {}
    errors = {}
    for name, rows in runs.items():
        low, high = [rows[str(ns)] for ns in GRIDS]
        shifts[name] = [
            high["lines"][key]["photon_eV"] - low["lines"][key]["photon_eV"]
            for key in LINES
        ] + [high["splitting_eV"] - low["splitting_eV"]]
        measured = ref[name]["lines"]
        if any(measured[key]["blend"] for key in LINES):
            if name != "Ne" or any(measured[key]["blend"] != "KL2,3" for key in LINES):
                raise ValueError("unexpected blend")
            if any(
                measured["KL2"][q] != measured["KL3"][q]
                for q in ("direct_eV", "direct_unc_eV", "ref")
            ):
                raise ValueError("inconsistent Ne blend")
            continue
        for key in LINES:
            row = measured[key]
            line = low["lines"][key]
            df = line["terms_eV"]["DF"]
            energies = dict(
                DF=df,
                DF_Breit=df + line["terms_eV"]["Breit"],
                full=line["photon_eV"],
                nist=row["theory_eV"],
            )
            for model, e in energies.items():
                errors.setdefault(model, {}).setdefault(name, {})[key] = (
                    e - row["direct_eV"]
                )
    stats = {}
    for model, cases in errors.items():
        if set(cases) != set(PANEL) - {"Ne"}:
            raise ValueError("ambiguous comparison set")
        v = np.array([[d[k] for k in LINES] for d in cases.values()])
        if not np.all(np.isfinite(v)):
            raise ValueError("nonfinite shifts")
        stats[model] = dict(
            mae_eV=np.abs(v).mean(),
            max_eV=np.abs(v).max(),
            split_mae_eV=np.abs(v[:, 1] - v[:, 0]).mean(),
        )
    # A live line may contain NumPy scalars. Comparing a numpy.float64
    # returns a numpy.bool_, which standard JSON cannot encode.
    radial = float(max(abs(v) for values in shifts.values() for v in values))
    wins = sum(
        abs(v[k]) < abs(errors["nist"][name][k])
        for name, v in errors["full"].items()
        for k in LINES
    )
    return dict(
        grid_delta_eV=shifts,
        max_grid_delta_eV=radial,
        radial_pass=radial < 1e-3,
        signed_error_eV=errors,
        summary=stats,
        lower_error=int(wins),
        passed=radial < 1e-3
        and all(x < stats["nist"][k] for k, x in stats["full"].items()),
    )


def report(runs):
    paths = [Path(__file__).resolve(), HERE / "nist.json"] + [
        ROOT / "src/atomx" / name
        for name in (
            "properties/transitions/k_emission.py",
            "properties/transitions/fluorescence.py",
            "methods/dirac_fock.py",
            "config/jj_coupling.py",
            "corrections/stack.py",
            "corrections/dbsr_breit.py",
            "corrections/qed.py",
            "potentials/nuclear.py",
            "constants.py",
        )
    ]
    ref = json.loads((HERE / "nist.json").read_text())
    return dict(
        sources={str(p.relative_to(ROOT)): digest(p) for p in paths},
        cases=runs,
        **summarize(runs, ref),
    )


def replay(archived):
    """Verify that frozen states still match the declared source snapshot."""
    checked = report(archived["cases"])
    if checked["sources"] != archived["sources"]:
        raise ValueError("source drift, regenerate the hole states")
    return checked


def solve_pair(pair):
    name, ns = pair
    z, mass, config = PANEL[name]
    return name, ns, k_alpha_doublet(z, config, mass_number=mass, ns=ns)


def compute(workers=1):
    """Solve distinct element/grid pairs and preserve the original table order."""
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("choose one to four single-thread workers")
    tasks = [(name, n) for name in PANEL for n in GRIDS]
    if workers == 1:
        rows = list(map(solve_pair, tasks))
    else:
        # Start expensive high-Z, high-dimension pairs first.
        tasks.sort(key=lambda t: PANEL[t[0]][0] * t[1] ** 2, reverse=True)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(solve_pair, tasks))
    by_key = {(name, ns): r for name, ns, r in rows}
    return {name: {str(n): by_key[name, n] for n in GRIDS} for name in PANEL}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tables", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument(
        "--workers",
        type=int,
        default=1,
        choices=range(1, 5),
        help="live single-thread processes, allow about 2 GiB per process",
    )
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    if args.tables and read_table(args.tables) != json.loads(
        (HERE / "nist.json").read_text()
    ):
        raise ValueError("source table drift")
    if args.replay:
        result = replay(json.loads((HERE / "xes.json").read_text()))
    else:
        result = report(compute(args.workers))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["summary"])
