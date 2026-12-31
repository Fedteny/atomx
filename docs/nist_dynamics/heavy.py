"""Cross-check the shared solver on the heavier closed-shell hold panel."""

import argparse
import json
import multiprocessing as mp
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from atomx.corrections.stack import CorrectionStack
from docs.nist_dynamics import fast
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.non_xas import xes

REF = run.HERE / "hold.json"
TABLE = run.HERE / "nist.json"
OUT = fast.HERE / "heavy.json"
LEGS = ("neutral", "K", "L2", "L3")
kl = run.kl


def sources():
    return (
        fast.sources()
        | run.sources()
        | {
            str(p.relative_to(xes.ROOT)): xes.digest(p)
            for p in (
                Path(__file__).resolve(),
                Path(hold.__file__).resolve(),
                REF,
                TABLE,
            )
        }
    )


def compute(n, h):
    z, m, c = run.NEW[n]
    target = kl.ke._parent(z, c)
    neutral = h == "neutral"
    if not neutral:
        target = [
            replace(s, occupation=s.occupation - int(s.label == kl.LABELS[h]))
            for s in target
        ]
    full = fast.shared_df.SharedDF(
        z, target, m, ns=200 if neutral else 120, corrections=False
    )
    if neutral:
        small = fast.seed.DFSolver(
            z,
            target,
            ns=60,
            ks=7,
            jj_configs=[kl.JJConfig(target, 1.0)],
            exchange="hf",
            exchange_contraction="orbital",
            nuclear="fermi",
            nuclear_mass_number=m,
            r_max=75.0,
            core_hole_stationary=True,
            starting_potential="tfda",
        )
    else:
        small = fast.old.vacancy_df.VacancyDF(
            z, target, m, ns=44, ks=7, corrections=False
        )
        full.include_breit = True
        full.correction_stack = CorrectionStack(
            se_backend=None, include_vp=False, include_wk_vp=False, include_breit=True
        )
    small._convol_cache = fast.shared_df.EqualGridCache(small.bsp_data)
    kwargs = dict(damping=0.5, damping_release_residual=1e-9) if neutral else {}
    a = small.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160, **kwargs)
    full.seed_orbitals = fast.seed.project_guess(a, full.bsp_data)
    small._convol_cache.release_shared_banks()
    r = full.solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    if not r.converged:
        raise ArithmeticError("unconverged")
    if neutral:
        poles, counts, gram = fast.prev.pt.removal_poles(r, fast.prev.LABELS, lmax=11)
        d = dict(
            spinor_sha256=fast.breit.spinor_hash(r.orbitals_by_subshell()),
            eps_Ha=r.orbital_energies,
            energy_Ha=r.total_energy,
            gram=gram,
            counts={str(k): v for k, v in counts.items()},
            terms_Ha={k: asdict(poles[l]) for k, l in kl.LABELS.items()},
        )
    else:
        app = r.correction_application
        breit = r.energy_components["E_Breit"]
        if (
            app.skipped
            or app.stage != "post_scf"
            or r.solver_diagnostics["_breit_provenance"]["mode"] != "dbsr_hf"
            or not abs(app.base_energy + breit - r.total_energy) < 1e-9
        ):
            raise ValueError("wrong correction stack")
        d = dict(occupation={v.label: v.occupation for v in r.subshells})
        native = kl.native_radial_state(r)
        occ = list(native.occupied)
        ws = native.correction_workspace()
        d.update(
            terms_Ha=dict(
                DF=app.base_energy, Breit=breit, VP=kl.compute_vp_energy(occ, ws, z)
            ),
            shabaev_Ha=kl.get_backend("shabaev").compute(occ, ws, z).E_SE,
            wk_Ha=kl.compute_wk_vp_energy(occ, ws, z, method="fmn"),
        )
        d.update(fast.breit.operators(r, h, m * fast.breit.U_ME))
    fast.prev.cp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    diag = r.solver_diagnostics
    return d | dict(
        nucleus=diag["_nuclear_profile"],
        iterations=r.iterations,
        residual=r.residual,
        update=diag["undamped_orbital_update_norm"],
        equation=diag["relative_equation_residual"],
        max_same_kappa_overlap=r.energy_components["max_same_kappa_overlap"],
    )


def worker(job):
    t = perf_counter()
    try:
        d = compute(*job)
    except (ValueError, ArithmeticError, RuntimeError) as e:
        d = {"failure": repr(e)}
    return d | dict(
        wall_s=perf_counter() - t,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def replay(data):
    cases = data["cases"]
    if cases.keys() != run.NEW.keys() or data["sources"] != sources():
        raise ValueError("changed panel")
    if any(d.keys() != set(LEGS) for d in cases.values()):
        raise ValueError("incomplete states")
    failed = {
        f"{n}-{h}": v["failure"]
        for n, d in cases.items()
        for h, v in d.items()
        if "failure" in v
    }
    if failed:
        return dict(passed=False, failed=failed)
    prior = compare.read(REF)["cases"]
    refs = compare.read(TABLE)
    hold.check_refs(refs)
    drift = {}
    pred = {}
    for n, d in cases.items():
        ref = prior[n]
        dif = {}
        for h, r in d.items():
            old = ref["v200"] if h == "neutral" else ref["h120"][h]
            hold.state(r, run.NEW[n][1])
            if (
                r["nucleus"] != old["nucleus"]
                or not 0 <= r["equation"] <= 1e-10
                or not 0 <= r["max_same_kappa_overlap"] < 1e-7
                or not 0 < r["peak_KiB"] < 3 * 1024**2
            ):
                raise ValueError("stationarity or resource drift")
            if h == "neutral":
                dif["poles"] = fast.old.old.compare_poles(r, old["partial"]["11"])
                values = ["energy_Ha"]
                maps = ["eps_Ha"]
            else:
                values = ["wk_Ha", "shabaev_Ha", "static_Ha", "finite_Ha", "zero_Ha"]
                maps = ["terms_Ha", "orbital_Ha", "delta_Ha", "csf_minus_trace_Ha"]
            for k in maps:
                if old[k].keys() != r[k].keys():
                    raise ValueError("incomplete ledger")
            dif[h] = max(
                [abs(old[k] - r[k]) for k in values]
                + [abs(v - old[k][l]) for k in maps for l, v in r[k].items()]
            )
        bare = hold.holes(n, {h: d[h] for h in kl.LABELS})
        p = pred[n] = compare.combine(
            bare, compare.parts(d["neutral"])["beyond_spherical"]
        )
        photon = max(
            abs(p[k] - v) for k, v in hold.prediction(n, ref)["unclipped"].items()
        )
        drift[n] = dict(terms_Ha=dif, photon_eV=photon)
    direct = {
        n: compare.old.doublet(*(v["lines"][k]["direct_eV"] for k in xes.LINES))
        for n, v in refs.items()
    }
    err, metrics = compare.score(pred, direct)
    return dict(
        passed=all(
            max(d["terms_Ha"].values()) < 1e-8 and d["photon_eV"] < 1e-6
            for d in drift.values()
        ),
        drift=drift,
        predictions_eV=pred,
        errors_eV=err,
        metrics=metrics,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compute", action="store_true")
    a = p.parse_args()
    if a.compute:
        start = perf_counter()
        before = sources()
        jobs = [(n, h) for h in LEGS for n in reversed(run.NEW)]
        cases = {n: {} for n in run.NEW}
        with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
            for (n, h), r in zip(jobs, pool.map(worker, jobs), strict=True):
                print(
                    n, h, r.get("failure", r.get("iterations")), r["wall_s"], flush=True
                )
                cases[n][h] = r
        data = dict(sources=before, cases=cases, wall_s=perf_counter() - start)
        data["report"] = replay(data)
        OUT.write_text(json.dumps(data, allow_nan=False) + "\n")
    d = compare.read(OUT)
    if replay(d) != d["report"]:
        raise ValueError("report drift")
    print(d["report"])
