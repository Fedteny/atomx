"""Compute and audit radial response in the predeclared three-element panel."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.properties.transitions import kl_magnetic as field
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
NAMES = ("Ca", "Xe", "Ba")
HOLES = run.breit.HOLES
NS = (120, 160)
AUX = ("shabaev", "vp", "wk", "nms", "sms")
TRIALS = dict(
    full={},
    zero=dict(coupling=0.0),
    half=dict(coupling=0.5),
    no_mix=dict(mix=False),
    limited={},
)


def worker_sources():
    root = xes.ROOT / "src/atomx"
    paths = [Path(field.__file__).resolve(), hold.HERE / "hold.json"]
    paths.extend(
        root / p
        for p in (
            "corrections/dbsr_breit.py",
            "numerics/radial_integration.py",
            "methods/rpa.py",
            "numerics/bspline/dirac_assembly.py",
            "angular/coefficients.py",
        )
    )
    sources = hold.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths
    }
    content = Path(__file__).read_bytes().split(b"\n# Scoring", 1)[0].rstrip()
    sources["worker_sha256"] = hashlib.sha256(content).hexdigest()
    return sources


def auxiliary(r, x, mass):
    shells = r.subshells
    occ = [(*u, s.occupation, s.kappa, s.label) for s, u in zip(shells, x, strict=True)]
    wave = {(s.n, s.kappa): (*u, s.occupation) for s, u in zip(shells, x, strict=True)}
    ws, z = r._bsp_data, r.Z
    cfg = [run.kl.JJConfig(shells, 1.0)]
    one = run.breit.recoil.recoil_radial_matrix([(*v[:2], v[3]) for v in occ], ws, z)
    nms = sum(s.occupation * one[i, i] for i, s in enumerate(shells))
    sms = run.breit.specific_recoil.configuration_average_recoil(
        occ, ws, Z=z, jj_configs=cfg
    )
    return dict(
        spinor_sha256=run.breit.spinor_hash(wave),
        dbsr_Ha=field.db.compute_dbsr_breit_energy(occ, ws, jj_configs=cfg),
        frozen_terms_Ha=dict(
            shabaev=run.kl.get_backend("shabaev").compute(occ, ws, z).E_SE,
            vp=run.kl.compute_vp_energy(occ, ws, z),
            wk=run.kl.compute_wk_vp_energy(occ, ws, z, method="fmn"),
            nms=nms / mass,
            sms=sms / mass,
        ),
    )


def directional(model, angles):
    chart = model.chart()
    v = np.random.default_rng(411).normal(size=len(angles)) / np.sqrt(abs(chart[1]))
    v /= np.linalg.norm(v)
    h = 1.0e-4
    values = [model.evaluate(chart, angles + i * h * v)[:2] for i in (-2, -1, 1, 2)]
    fd = np.dot([1, -8, 8, -1], values) / (12 * h)
    analytic = [g @ v for g in model.evaluate(chart, angles)[2:]]
    return dict(values_Ha=values, finite_Ha=fd.tolist(), analytic_Ha=analytic)


def calculate(name, hole, ns):
    start = time.perf_counter()
    r, ledger = run.kl.vacancy(*run.ALL[name], hole, ns)
    csf = run.breit.csf_for(r.subshells, hole)
    ledger.update(
        J2=csf.total_J2,
        parity=csf.parity,
        spinor_sha256=run.breit.spinor_hash(r.orbitals_by_subshell()),
    )
    scf = time.perf_counter()
    model = field.MagneticResponse(r, hole)
    results = {}
    for key, kwargs in TRIALS.items():
        t0 = time.perf_counter()
        x, sol = model.solve(**(dict(limit=4 * r.Z**2) if key == "limited" else kwargs))
        sol["wall_s"] = time.perf_counter() - t0
        results[key] = sol
        if key == "full":
            elapsed = time.perf_counter() - scf
            check = directional(model, x)
            changed = model.unpack(model.chart(), x)[0]
            extra = auxiliary(r, changed, run.ALL[name][1] * run.breit.U_ME)
    model.dc.cache.release_shared_banks()
    return dict(
        reference=ledger,
        trials=results,
        derivative=check,
        endpoint=extra,
        scf_s=scf - start,
        response_s=elapsed,
    )


def worker(task):
    name, hole, ns = task
    before = time.perf_counter()
    cpu = time.process_time()
    try:
        out = calculate(name, hole, ns)
    except Exception as err:
        out = dict(failure=repr(err))
    out.update(
        name=name,
        hole=hole,
        ns=ns,
        cpu_s=time.process_time() - cpu,
        wall_s=time.perf_counter() - before,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    print(
        task,
        out.get("failure", "OK"),
        out["wall_s"],
        out["cpu_s"],
        out["peak_MiB"],
        flush=True,
    )
    return out


def compute(path, workers):
    start = time.perf_counter()
    sources = worker_sources()
    load = os.getloadavg()
    tasks = [(n, h, ns) for n in NAMES for ns in NS for h in HOLES]
    data = dict(sources=sources, workers=workers, load_before=load, states=[])
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for out in pool.imap_unordered(worker, tasks):
            data["states"].append(out)
            hold.save(path, data)
    if worker_sources() != sources:
        raise ValueError("worker source drift")
    data.update(
        wall_s=time.perf_counter() - start,
        load_after=os.getloadavg(),
        parent_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    hold.save(path, data)
    return data


# Scoring is independent of worker execution. Read Direct and Theory only here.
def prior_state(archive, name, ns, hole):
    if name != "Ca":
        return archive["cases"][name][f"h{ns}"][hole]
    if ns == 120:
        return archive["controls"][name][hole]
    p = run.qed.HERE
    q = compare.read(p / "qed.json")["cases"][name]["160"][hole]
    b = compare.read(p / "breit.json")["cases"][name]["160"]["states"][hole]
    if b["spinor_sha256"] != q["spinor_sha256"]:
        raise ValueError("inconsistent Ca160 spinors")
    return b | dict(shabaev_Ha=q["se_Ha"]["shabaev"], wk_Ha=q["wk_Ha"])


def check_state(row, old):
    name, hole, ns = row["name"], row["hole"], row["ns"]
    if "failure" in row:
        raise ArithmeticError(f"{name} {hole} ns={ns}: {row['failure']}")
    ref, trials = row["reference"], row["trials"]
    end = row["endpoint"]
    hold.state(ref, run.ALL[name][1])
    # The old Ca 160 control used a different exchange contraction order.
    # Match scalar terms and states there, all other spinors byte-for-byte.
    terms = ref["terms_Ha"]
    z, _, config = run.ALL[name]
    shells = run.kl.ke._parent(z, config)
    kappa = next(s.kappa for s in shells if s.label == run.kl.LABELS[hole])
    occupied_rotations = sum(s.kappa == kappa for s in shells) - 1
    if (
        (ref["J2"], ref["parity"]) != HOLES[hole]
        or any(ref[k] != old[k] for k in ("occupation", "nucleus", "J2", "parity"))
        or ((name, ns) != ("Ca", 160) and old["spinor_sha256"] != ref["spinor_sha256"])
        or set(terms) != {"DF", "Breit", "VP"}
        or not all(abs(v - old["terms_Ha"][k]) < 1e-8 for k, v in terms.items())
        or not all(abs(old[k] - ref[k]) < 1e-8 for k in ("shabaev_Ha", "wk_Ha"))
        or not 0 <= ref["max_same_kappa_overlap"] < 1e-7
        or not 0 < row["peak_MiB"] < 2048
        or not 0 < row["response_s"] < row["wall_s"]
        or trials.keys() != TRIALS.keys()
    ):
        raise ValueError(f"{name} {hole} ns={ns}: mismatched vacancy, costs or trials")
    f = trials["full"]
    m = f["occupied_rotations"]
    if (
        m != occupied_rotations
        or not 0 < m < f["dimension"]
        or not 0 < trials["limited"]["dimension"] < f["dimension"]
        or trials["no_mix"]["dimension"] != f["dimension"] - m
        or not abs(end["dbsr_Ha"] - f["breit_Ha"]) < 1e-9
        or len(end["spinor_sha256"]) != 64
        or not set(end["spinor_sha256"]) <= set("0123456789abcdef")
        or end["spinor_sha256"] == ref["spinor_sha256"]
        or set(end["frozen_terms_Ha"]) != set(AUX)
        or not np.all(np.isfinite(list(end["frozen_terms_Ha"].values())))
    ):
        raise ValueError("invalid endpoint or rotation space")
    for key, t in trials.items():
        coupling = TRIALS[key].get("coupling", 1)
        dc = t["dc_Ha"] - terms["DF"]
        b = t["breit_Ha"] - terms["Breit"]
        if not (
            abs(t["dc_change_Ha"] - dc) < 1e-12
            and abs(t["breit_change_Ha"] - b) < 1e-12
            and abs(t["response_Ha"] - dc - coupling * b) < 1e-12
            and 0 <= t["gradient_Ha"] < 1e-6
            and 0 <= t["dc_gradient_Ha"] < np.inf
            and 0 <= t["breit_gradient_Ha"] < np.inf
            and 0 <= t["gram"] < 1e-7
            and abs(t["dc_gradient_Ha"] - coupling * t["breit_gradient_Ha"])
            <= t["gradient_Ha"] + 1e-12
            and 0.99 <= t["minimum_retained"] <= 1 + 1e-7
            and 0 <= t["angle_norm"] <= 0.1
            and t["occupied_rotations"] == (0 if key == "no_mix" else m)
            and (key in ("no_mix", "limited") or t["dimension"] == f["dimension"])
            and 1 <= t["iterations"] <= 80
        ):
            raise ValueError(f"invalid {key} response")
    zero = trials["zero"]
    integral = (
        zero["breit_change_Ha"]
        + 4 * trials["half"]["breit_change_Ha"]
        + f["breit_change_Ha"]
    ) / 6
    hf = integral - (f["response_Ha"] - zero["response_Ha"])
    d = row["derivative"]
    fd = np.dot([1, -8, 8, -1], d["values_Ha"]) / (12 * 1e-4)
    diff = abs(fd - d["analytic_Ha"])
    if not (
        np.allclose(fd, d["finite_Ha"], rtol=0, atol=[1e-7, 1e-10])
        and diff[0] < 2e-6
        and diff[1] < 2e-8
        and abs(sum(d["analytic_Ha"])) <= f["gradient_Ha"] + 1e-12
        and abs(hf) < 1e-7
        and zero["angle_norm"] == 0
        and abs(zero["dc_change_Ha"]) < 1e-8
        and abs(zero["breit_change_Ha"]) < 1e-9
    ):
        raise ArithmeticError(f"{name} {hole} ns={ns}: derivative or path disagreement")
    recoil = old["delta_Ha"]
    original = dict(
        shabaev=ref["shabaev_Ha"],
        vp=terms["VP"],
        wk=ref["wk_Ha"],
        nms=recoil["nms"],
        sms=recoil["sms"],
    )
    changed = {k: end["frozen_terms_Ha"][k] - original[k] for k in AUX}
    return dict(
        bare=terms["DF"] + terms["Breit"] + sum(original.values()) + recoil["freq"],
        dc=f["dc_change_Ha"],
        breit=f["breit_change_Ha"],
        full=f["response_Ha"],
        no_mix=trials["no_mix"]["response_Ha"],
        limited=trials["limited"]["response_Ha"],
        nonlinear=f["response_Ha"] - f["breit_change_Ha"] / 2,
        **changed,
        frozen_sensitivity=sum(changed.values()),
    ), dict(
        path=abs(hf),
        dc_derivative=diff[0],
        breit_derivative=diff[1],
        endpoint=abs(end["dbsr_Ha"] - f["breit_Ha"]),
    )


def emission(states):
    """Vacancy total energy of K minus that of L, never electron addition."""
    return compare.old.doublet(
        *((states["K"] - states[h]) * HARTREE_EV for h in ("L2", "L3"))
    )


def summarize(data):
    if data["sources"] != worker_sources():
        raise ValueError("stale worker sources")
    rows = {(r["name"], r["ns"], r["hole"]): r for r in data["states"]}
    if set(rows) != {(n, ns, h) for n in NAMES for ns in NS for h in HOLES} or len(
        rows
    ) != len(data["states"]):
        raise ValueError("incomplete or ambiguous state panel")
    if not (
        1 <= data["workers"] <= 4
        and 0 < data["wall_s"] < np.inf
        and 0 < data["parent_peak_MiB"] < 2048
        and all(
            0 < r["cpu_s"] < np.inf and 0 < r["wall_s"] <= data["wall_s"]
            for r in rows.values()
        )
    ):
        raise ValueError("invalid recorded costs")
    archive = compare.read(hold.HERE / "hold.json")
    frozen = hold.replay(archive)
    old = compare.read(compare.HERE / "comparison.json")["energies_eV"]
    refs = compare.read(xes.HERE / "nist.json") | compare.read(hold.HERE / "nist.json")
    direct = frozen["panels"]["combined"]["direct_eV"]
    direct = {n: direct[n] for n in NAMES}
    energies = {"NIST": {}, "unclipped": {}, "responded": {}}
    shifts = {}
    drifts = {}
    checks = []
    for n in NAMES:
        energies["NIST"][n] = compare.old.doublet(
            *(refs[n]["lines"][k]["theory_eV"] for k in xes.LINES)
        )
        baseline = (
            old["unclipped"][n] if n == "Ca" else frozen["predictions"][n]["unclipped"]
        )
        energies["unclipped"][n] = baseline
        shifts[n] = {}
        for ns in NS:
            states = {}
            for h in HOLES:
                states[h], test = check_state(
                    rows[n, ns, h], prior_state(archive, n, ns, h)
                )
                checks.append(test)
            shifts[n][str(ns)] = {
                k: emission({h: s[k] for h, s in states.items()}) for k in states["K"]
            }
        a, b = shifts[n]["120"], shifts[n]["160"]
        previous = (
            old["previous"][n] if n == "Ca" else frozen["predictions"][n]["previous"]
        )
        if not all(abs(previous[k] - a["bare"][k]) < 1e-6 for k in xes.LINES):
            raise ValueError("mismatched pre-correlation baseline")
        energies["responded"][n] = compare.combine(baseline, a["full"])
        drifts[n] = {k: compare.combine(b[k], a[k], -1) for k in ("full", "bare")}
        drifts[n]["total"] = compare.combine(drifts[n]["bare"], drifts[n]["full"])
    errors, metrics = {}, {}
    for k, e in energies.items():
        errors[k], metrics[k] = compare.score(e, direct)
    numerical = all(abs(v) < 0.01 for d in drifts.values() for v in d["total"].values())
    wins = {
        k: numerical
        and all(metrics["responded"][v] < metrics[k][v] for v in compare.old.GATES)
        for k in ("unclipped", "NIST")
    }
    hypothesis = {
        n: shifts[n]["120"]["full"]["centroid"] > 0
        and abs(errors["responded"][n]["centroid"])
        <= abs(errors["unclipped"][n]["centroid"]) / 2
        for n in ("Xe", "Ba")
    }
    hypothesis["Ca"] = abs(shifts["Ca"]["120"]["full"]["centroid"]) <= 0.1
    return dict(
        direct_eV=direct,
        energies_eV=energies,
        errors_eV=errors,
        metrics=metrics,
        paired_mae_difference_eV={
            k: compare.sensitivity(
                dict(unclipped=errors["responded"], NIST=errors[k]), refs
            )["independent_direct_range_eV"]
            for k in wins
        },
        increments_eV=shifts,
        drifts_eV=drifts,
        max_errors_Ha={k: max(c[k] for c in checks) for k in checks[0]},
        numerical_pass=numerical,
        beats_all_three=wins,
        hypothesis=hypothesis,
        cpu_s=sum(r["cpu_s"] for r in rows.values()),
        worker_wall_sum_s={
            k: sum(r[k] for r in rows.values())
            for k in ("scf_s", "response_s", "wall_s")
        },
        rss_bound_MiB=data["workers"] * max(r["peak_MiB"] for r in rows.values())
        + data["parent_peak_MiB"],
    )


def replay(data):
    if (
        data["script_sha256"] != xes.digest(Path(__file__))
        or summarize(data) != data["report"]
    ):
        raise ValueError("stale analysis or report")
    return data["report"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    cmd = ap.add_mutually_exclusive_group()
    cmd.add_argument("--compute", type=Path)
    cmd.add_argument("--collect", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    ap.add_argument("--output", type=Path, default=HERE / "field.json")
    args = ap.parse_args()
    if args.compute or args.collect:
        data = (
            compute(args.compute, args.workers)
            if args.compute
            else compare.read(args.collect)
        )
        data.update(report=summarize(data), script_sha256=xes.digest(Path(__file__)))
        hold.save(args.output, data)
    report = replay(compare.read(args.output))
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "metrics",
                    "max_errors_Ha",
                    "hypothesis",
                    "beats_all_three",
                    "numerical_pass",
                )
            },
            indent=2,
        )
    )
