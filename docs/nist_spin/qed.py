"""Re-evaluate self-energy screening and WK on matched K/L vacancy states."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from atomx.constants import HARTREE_EV
from atomx.methods.dirac_fock import DiracFock
from atomx.properties.transitions import k_emission as ke
from atomx.properties.transitions.kl_corrections import radiative_terms
from atomx.types import NuclearModel
from docs.nist_spin import breit, oracle
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
METHODS = ("mohr", "welton", "shabaev")


def calculate(pair, *, joint=False):
    name, ns = pair
    z, mass, config = xes.PANEL[name]
    method = DiracFock(
        nuclear=NuclearModel.FERMI,
        nuclear_mass_number=mass,
        basis_order=11,
        breit=True,
        qed=True,
        core_hole_stationary=True,
    )
    parent = ke._parent(z, config)
    states = {}
    magnetic = {}
    if joint:
        baseline = json.loads(breit.OLD.read_bytes())["cases"][name][str(ns)]
    for hole in ("K", "L2", "L3"):
        result, state = ke._state(z, parent, hole, method, ns)
        if joint:
            data = state.copy()
            data["baseline_max_error_Ha"] = breit.check_state(
                state, baseline["states"][hole]
            )
            data.update(breit.operators(result, hole, mass * breit.U_ME))
            magnetic[hole] = data
        state["spinor_sha256"] = breit.spinor_hash(result.orbitals_by_subshell())
        state.update(radiative_terms(result))
        states[hole] = state
    if joint:
        return states, dict(
            Z=z,
            config=config,
            mass_number=mass,
            mass_me=mass * breit.U_ME,
            ns=ns,
            charge=1,
            states=magnetic,
        )
    return states


def compute(workers, *, joint=False):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("expected one to four workers")
    work = partial(calculate, joint=joint)
    tasks = sorted(
        ((name, n) for name in xes.PANEL for n in xes.GRIDS),
        key=lambda p: xes.PANEL[p[0]][0] * p[1] ** 2,
        reverse=True,
    )
    if workers == 1:
        rows = list(map(work, tasks))
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(work, tasks))
    states = dict(zip(tasks, rows, strict=True))

    def collect(index):
        return {
            name: {
                str(n): states[name, n][index] if joint else states[name, n]
                for n in xes.GRIDS
            }
            for name in xes.PANEL
        }

    if joint:
        return collect(0), collect(1)
    return collect(None)


def validate(state, old):
    breit.check_state(state, old)
    if not (
        0 < state["wk_Ha"] < abs(state["terms_Ha"]["VP"])
        and 0 <= state["residual"] <= 1e-9
        and 0 <= state["update"] <= 1e-8
        and 0 <= state["max_same_kappa_overlap"] <= 1e-7
    ):
        raise ValueError("invalid WK sign, magnitude or convergence")
    occ, levels = state["occupation"], state["orbitals"]
    if set(levels) != set(occ) or set(state["se_Ha"]) != set(METHODS):
        raise ValueError("incomplete radiative ledger")
    for level in levels.values():
        ref = level["reference"]
        if not (
            0 < ref["overlap"] <= 1
            and 0 < level["overlap"] <= 1
            and ref["energy_Ha"] < 0
        ):
            raise ValueError("invalid finite nuclear overlap")
        expected = level["bare_Ha"] * level["overlap"] / ref["overlap"]
        if expected != level["welton_Ha"]:
            raise ValueError("Welton screening drift")
    for method in METHODS:
        total = sum(n * levels[k][method + "_Ha"] for k, n in occ.items())
        if not abs(total - state["se_Ha"][method]) < 1e-12:
            raise ValueError("self energy contraction mismatch")
    if not abs(state["terms_Ha"]["SE"] - state["se_Ha"]["mohr"]) < 1e-12:
        raise ValueError("baseline self energy mismatch")


def line(states, key):
    """Symmetric product rule distinguishes occupation and radial relaxation."""
    a, b = states["K"], states[key[1:]]
    base = ke._line(a, b)["photon_eV"]
    wk = (a["wk_Ha"] - b["wk_Ha"]) * HARTREE_EV
    parts = {}
    for method in METHODS:
        occupation = radial = spectator = 0.0
        for k, n in a["occupation"].items():
            m = b["occupation"][k]
            x, y = (s["orbitals"][k][method + "_Ha"] * HARTREE_EV for s in (a, b))
            occupation += (n - m) * (x + y) / 2
            radial += (n + m) * (x - y) / 2
            if n == m:
                spectator += n * (x - y)
        total = (a["se_Ha"][method] - b["se_Ha"][method]) * HARTREE_EV
        if not abs(occupation + radial - total) < 1e-10:
            raise ArithmeticError("SE occupation and relaxation mismatch")
        parts[method] = dict(
            occupation=occupation,
            relaxation=radial,
            spectator_subset=spectator,
            total=total,
        )
    se = {k: v["total"] - parts["mohr"]["total"] for k, v in parts.items()}
    return dict(baseline_eV=base, wk_eV=wk, se_eV=parts, replace_se_eV=se)


def sources():
    files = [
        Path(__file__).resolve(),
        Path(breit.__file__).resolve(),
        Path(oracle.__file__).resolve(),
        HERE / "oracle.json",
        xes.HERE / "xes.json",
    ]
    files.extend(
        xes.ROOT / "src/atomx" / s
        for s in (
            "properties/transitions/kl_corrections.py",
            "methods/hydrogenic_reference.py",
            "physics/dirac.py",
            "numerics/bspline/dirac_assembly.py",
            "numerics/radial_workspace.py",
            "corrections/qedmod/fse.py",
            "corrections/qedmod/shabaev.py",
            "corrections/qedmod/mohr.py",
            "corrections/qedmod/wk.py",
            "data/fse_tables.py",
            "data/mohr_se.py",
            "radial_state.py",
        )
    )
    return {str(p.relative_to(xes.ROOT)): xes.digest(p) for p in files}


def report(cases):
    base = xes.replay(json.loads((xes.HERE / "xes.json").read_bytes()))["cases"]
    if cases.keys() != base.keys():
        raise ValueError("incomplete elements")
    lines = {}
    changes = []
    for name, grids in base.items():
        if cases[name].keys() != grids.keys():
            raise ValueError("incomplete grids")
        lines[name] = {}
        for ns, original in grids.items():
            states = cases[name][ns]
            if states.keys() != original["states"].keys():
                raise ValueError("incomplete vacancies")
            for h, s in states.items():
                validate(s, original["states"][h])
                for k, v in s["orbitals"].items():
                    if v["reference"] != states["K"]["orbitals"][k]["reference"]:
                        raise ValueError("inconsistent hydrogenic reference")
                    other = cases[name]["120"][h]["orbitals"][k]
                    changes.append(
                        abs(
                            v["overlap"] / v["reference"]["overlap"]
                            - other["overlap"] / other["reference"]["overlap"]
                        )
                    )
            lines[name][ns] = {k: line(states, k) for k in xes.LINES}
    return dict(
        sources=sources(),
        cases=cases,
        lines=lines,
        max_screening_ratio_change=max(changes),
    )


def replay(archive):
    if report(archive["cases"]) != archive:
        raise ValueError("radiative source or archive drift")
    return archive


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument(
        "--joint-breit",
        type=Path,
        help="also evaluate transverse exchange and recoil on the same DF states",
    )
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    before = sources()
    if args.replay:
        report_data = replay(json.loads((HERE / "qed.json").read_bytes()))
    elif args.joint_breit:
        if args.joint_breit.resolve() == args.output.resolve():
            ap.error("choose different outputs for the two ledgers")
        base = xes.replay(json.loads(breit.OLD.read_bytes()))
        cases, magnetic = compute(args.workers, joint=True)
        report_data = report(cases)
        ledger = breit.report(
            magnetic, base["cases"], json.loads(breit.TABLE.read_bytes())
        )
    else:
        report_data = report(compute(args.workers))
    if before != report_data["sources"]:
        raise ValueError("source changed during calculation")
    args.output.write_text(json.dumps(report_data, indent=2, allow_nan=False) + "\n")
    if args.joint_breit:
        args.joint_breit.write_text(
            json.dumps(ledger, indent=2, allow_nan=False) + "\n"
        )
