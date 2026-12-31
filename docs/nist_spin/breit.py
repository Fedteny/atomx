"""State-resolved transverse exchange and nuclear recoil in the K-alpha panel."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants

from atomx.angular.csf_hamiltonian import csf_signature, exact_block_matrix
from atomx.config.csf import enumerate_jj_csfs
from atomx.config.jj_coupling import JJConfig
from atomx.constants import ELECTRON_MASS_KG, HARTREE_EV
from atomx.corrections import recoil, specific_recoil
from atomx.methods.dirac_fock import DiracFock
from atomx.physics.csf import breit_ci, matrix, transverse
from atomx.properties.transitions import k_emission as ke
from atomx.types import NuclearModel
from docs.non_xas import xes

U_ME = physical_constants["atomic mass constant"][0] / ELECTRON_MASS_KG
HOLES = {"K": (1, 1), "L2": (1, -1), "L3": (3, -1)}
TERMS = ("freq", "nms", "sms")
OLD = xes.HERE / "xes.json"
TABLE = xes.HERE / "nist.json"


def csf_for(shells, hole):
    """Select a single jj vacancy. The nonrelativistic 2p5 parent has two Js."""
    occupied = {s.label: s.occupation for s in shells}
    matches = [
        c
        for c in enumerate_jj_csfs(breit_ci.configuration_string_of(shells))
        if {s.label: s.occupation for s in c.subshells} == occupied
        and (c.total_J2, c.parity) == HOLES[hole]
    ]
    if len(matches) != 1:
        raise ValueError("ambiguous or missing one-hole CSF")
    return matches[0]


def check_state(state, archived):
    if any(state[k] != archived[k] for k in ("occupation", "nucleus")):
        raise ValueError("changed vacancy or nuclear profile")
    terms = state["terms_Ha"]
    if set(terms) != {"DF", "Breit", "SE", "VP"}:
        raise ValueError("changed correction ledger")
    error = max(
        abs(state["energy_Ha"] - archived["energy_Ha"]),
        *(abs(terms[k] - archived["terms_Ha"][k]) for k in terms),
    )
    if not error <= 1e-9:
        raise ValueError("hole energy drift")
    return error


def spinor_hash(raw):
    h = hashlib.sha256()
    for (n, kappa), (p, q, count) in sorted(raw.items()):
        h.update(np.asarray([n, kappa, count], dtype="<f8").tobytes())
        h.update(np.asarray([p, q], dtype="<f8").tobytes())
    return h.hexdigest()


def operators(result, hole, mass):
    shells = result.subshells
    csf = csf_for(shells, hole)
    configs = [JJConfig(shells, 1.0)]
    raw = result.orbitals_by_subshell()
    ws = result._bsp_data
    z, ns = result.Z, ws["ns"]
    if {key: value[2] for key, value in raw.items()} != {
        (s.n, s.kappa): s.occupation for s in shells
    }:
        raise ValueError("inconsistent radial occupation")
    waves = {key: item[:2] for key, item in raw.items()}
    eps = {(s.n, s.kappa): result.orbital_energies[s.label] for s in shells}
    args = waves, ws, z, ns
    static = breit_ci.breit_configuration_average(*args, configs)
    finite = breit_ci.breit_configuration_average(*args, configs, orbital_energies=eps)
    sig = [csf_signature(csf)]

    def contract(evaluator):
        return exact_block_matrix(
            sig, lambda _: 0.0, breit_evaluator=evaluator, verify=False
        )[0, 0]

    static_csf = contract(matrix._breit_radial_evaluator(*args))
    finite_csf = contract(transverse.radial_evaluator(waves, ws, eps))
    zero_csf = contract(
        transverse.radial_evaluator(waves, ws, {key: 0.0 for key in waves})
    )
    occ = [(*waves[s.n, s.kappa], s.occupation, s.kappa, s.label) for s in shells]
    onebody = recoil.recoil_radial_matrix([(*x[:2], x[3]) for x in occ], ws, z)
    nms = sum(s.occupation * onebody[i, i] for i, s in enumerate(shells))
    sms = specific_recoil.configuration_average_recoil(occ, ws, Z=z, jj_configs=configs)
    nms_csf = recoil.recoil_state_parameters([csf], np.ones((1, 1)), waves, ws, z)[0]
    sms_csf = specific_recoil.momentum_recoil_matrix([csf], waves, ws, Z=z)[0, 0]
    return dict(
        J2=csf.total_J2,
        parity=csf.parity,
        spinor_sha256=spinor_hash(raw),
        orbital_Ha={s.label: eps[s.n, s.kappa] for s in shells},
        static_Ha=static,
        finite_Ha=finite,
        zero_Ha=zero_csf,
        static_minus_dbsr_Ha=static - result.energy_components["E_Breit"],
        csf_minus_trace_Ha=dict(
            static=static_csf - static,
            finite=finite_csf - finite,
            nms=(nms_csf - nms) / mass,
            sms=(sms_csf - sms) / mass,
        ),
        delta_Ha=dict(freq=finite - static, nms=nms / mass, sms=sms / mass),
    )


def calculate(name, ns, old):
    z, a, config = xes.PANEL[name]
    mass = a * U_ME
    parent = ke._parent(z, config)
    method = DiracFock(
        nuclear=NuclearModel.FERMI,
        nuclear_mass_number=a,
        basis_order=11,
        breit=True,
        qed=True,
        core_hole_stationary=True,
    )
    states = {}
    for hole in HOLES:
        result, state = ke._state(z, parent, hole, method, ns)
        state["baseline_max_error_Ha"] = check_state(state, old["states"][hole])
        state.update(operators(result, hole, mass))
        states[hole] = state
    return dict(
        Z=z, config=config, mass_number=a, mass_me=mass, ns=ns, charge=1, states=states
    )


def compute(base, workers):
    tasks = [(name, n) for name in xes.PANEL for n in xes.GRIDS]
    if workers == 1:
        results = {(k, n): calculate(k, n, base[k][str(n)]) for k, n in tasks}
    else:
        tasks.sort(key=lambda pair: xes.PANEL[pair[0]][0] * pair[1] ** 2, reverse=True)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {
                (k, n): pool.submit(calculate, k, n, base[k][str(n)]) for k, n in tasks
            }
            results = {pair: f.result() for pair, f in futures.items()}
    return {k: {str(n): results[k, n] for n in xes.GRIDS} for k in xes.PANEL}


def line(states, key, original, ref):
    start, end = states["K"], states[key[1:]]
    baseline = (start["energy_Ha"] - end["energy_Ha"]) * HARTREE_EV
    np.testing.assert_allclose(baseline, original["photon_eV"], atol=1e-8, rtol=0)
    delta = {
        term: (start["delta_Ha"][term] - end["delta_Ha"][term]) * HARTREE_EV
        for term in TERMS
    }
    updated = baseline + sum(delta.values())
    static = (start["static_minus_dbsr_Ha"] - end["static_minus_dbsr_Ha"]) * HARTREE_EV
    return dict(
        baseline_eV=baseline,
        delta_eV=delta,
        corrected_eV=updated,
        static_minus_dbsr_eV=static,
        frequencies_only_eV=baseline + delta["freq"],
        recoil_only_eV=baseline + delta["nms"] + delta["sms"],
        nist_theory_eV=ref["theory_eV"],
        direct_eV=None if ref["blend"] else ref["direct_eV"],
    )


def validate(case, old):
    for key in ("Z", "config", "ns", "charge", "mass_number"):
        if case[key] != old[key]:
            raise ValueError("different DF case")
    if case["mass_me"] != case["mass_number"] * U_ME:
        raise ValueError("changed mass")
    if set(case["states"]) != set(HOLES):
        raise ValueError("incomplete vacancy set")
    for key, s in case["states"].items():
        if (s["J2"], s["parity"]) != HOLES[key]:
            raise ValueError("wrong hole quantum numbers")
        if s["baseline_max_error_Ha"] != check_state(s, old["states"][key]):
            raise ValueError("wrong baseline residual")
        np.testing.assert_allclose(
            s["delta_Ha"]["freq"], s["finite_Ha"] - s["static_Ha"], atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            s["static_minus_dbsr_Ha"],
            s["static_Ha"] - s["terms_Ha"]["Breit"],
            atol=1e-14,
            rtol=0,
        )
        if not (
            0 <= s["residual"] <= 1e-9
            and 0 <= s["update"] <= 1e-8
            and 0 <= s["max_same_kappa_overlap"] <= 1e-7
            and set(s["csf_minus_trace_Ha"]) == {"static", "finite", "sms", "nms"}
            and set(s["delta_Ha"]) == set(TERMS)
        ):
            raise ValueError("incomplete energy or state diagnostics")


def score(cases, refs):
    summary = {}
    for model in (
        "baseline",
        "frequencies_only",
        "recoil_only",
        "corrected",
        "nist_theory",
    ):
        err = {}
        for name in xes.PANEL:
            rows = cases[name]["120"]["lines"]
            if name == "Ne":
                if any(row["direct_eV"] is not None for row in rows.values()):
                    raise ValueError("Ne positions must remain unresolved")
                continue
            err[name] = {
                key: rows[key][model + "_eV"] - refs[name]["lines"][key]["direct_eV"]
                for key in xes.LINES
            }
        errors = np.array([[row[key] for key in xes.LINES] for row in err.values()])
        summary[model] = dict(
            mae_eV=np.mean(abs(errors)),
            max_eV=np.max(abs(errors)),
            split_mae_eV=np.mean(abs(errors[:, 1] - errors[:, 0])),
            signed_error_eV=err,
        )
    return summary


def report(cases, base, refs):
    if set(cases) != set(xes.PANEL):
        raise ValueError("missing element")
    drift = {}
    all_states, all_lines = [], []
    for name, grids in cases.items():
        if set(grids) != {str(n) for n in xes.GRIDS}:
            raise ValueError("different grid set")
        for n, case in grids.items():
            old = base[name][n]
            validate(case, old)
            rows = {
                key: line(
                    case["states"], key, old["lines"][key], refs[name]["lines"][key]
                )
                for key in xes.LINES
            }
            case["lines"] = rows
            all_states.extend(case["states"].values())
            all_lines.extend(rows.values())
            case["splitting"] = dict(
                baseline_eV=rows["KL3"]["baseline_eV"] - rows["KL2"]["baseline_eV"],
                corrected_eV=rows["KL3"]["corrected_eV"] - rows["KL2"]["corrected_eV"],
                delta_eV={
                    k: rows["KL3"]["delta_eV"][k] - rows["KL2"]["delta_eV"][k]
                    for k in TERMS
                },
            )
        drift[name] = {}
        for label in (*xes.LINES, "splitting"):
            low, high = (
                g["splitting"] if label == "splitting" else g["lines"][label]
                for g in (grids["120"], grids["160"])
            )
            drift[name][label] = {
                k: high["delta_eV"][k] - low["delta_eV"][k] for k in TERMS
            }
            drift[name][label]["corrected"] = high["corrected_eV"] - low["corrected_eV"]
    checks = dict(
        baseline_Ha=max(s["baseline_max_error_Ha"] for s in all_states),
        dbsr_Ha=max(abs(s["static_minus_dbsr_Ha"]) for s in all_states),
        dbsr_line_eV=max(abs(item["static_minus_dbsr_eV"]) for item in all_lines),
        zero_Ha=max(abs(s["zero_Ha"] - s["static_Ha"]) for s in all_states),
        csf_Ha=max(
            abs(v) for s in all_states for v in s["csf_minus_trace_Ha"].values()
        ),
        grid_eV=max(
            abs(v)
            for elem in drift.values()
            for item in elem.values()
            for v in item.values()
        ),
    )
    passed = bool(
        checks["dbsr_Ha"] <= 1e-5
        and checks["dbsr_line_eV"] <= 0.001
        and checks["zero_Ha"] <= 1e-8
        and checks["csf_Ha"] <= 1e-8
        and checks["grid_eV"] <= 0.001
    )
    summary = score(cases, refs)
    wins = {
        other: passed
        and all(
            summary["corrected"][k] < summary[other][k]
            for k in ("mae_eV", "max_eV", "split_mae_eV")
        )
        for other in ("baseline", "nist_theory")
    }
    files = [Path(__file__).resolve(), OLD, TABLE, Path(xes.__file__).resolve()] + [
        xes.ROOT / "src/atomx" / path
        for path in (
            "physics/csf/breit_ci.py",
            "physics/csf/retardation.py",
            "physics/csf/transverse.py",
            "physics/csf/matrix.py",
            "angular/csf_hamiltonian.py",
            "numerics/helmholtz.py",
            "corrections/recoil.py",
            "corrections/specific_recoil.py",
            "angular/coefficients.py",
            "config/csf.py",
            "physics/csf/one_body.py",
        )
    ]
    return dict(
        sources={str(p.relative_to(xes.ROOT)): xes.digest(p) for p in files},
        u_me=U_ME,
        HARTREE_EV=HARTREE_EV,
        mass_model="A u, no isotope mixture",
        cases=cases,
        checks=checks,
        numerical_pass=passed,
        grid_delta_eV=drift,
        summary=summary,
        beats=wins,
    )


def run(workers=1, replay=None):
    baseline = xes.replay(json.loads(OLD.read_bytes()))
    refs = json.loads(TABLE.read_bytes())
    base = baseline["cases"]
    cases = (
        compute(base, workers)
        if replay is None
        else json.loads(json.dumps(replay["cases"]))
    )
    result = report(cases, base, refs)
    if replay is not None and result != replay:
        raise ValueError("archive or source drift")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    archive = (
        json.loads(Path(__file__).with_suffix(".json").read_bytes())
        if args.replay
        else None
    )
    print(json.dumps(run(args.workers, archive), indent=2, allow_nan=False))
