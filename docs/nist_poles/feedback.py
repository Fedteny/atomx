"""After unblinding, repeat the static Breit and first-order radiative response on filled f shells."""

import json
import multiprocessing as mp
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from atomx.corrections.stack import CorrectionStack
from docs.nist_dynamics import fast
from docs.nist_next import run
from docs.nist_poles import blind
from docs.nist_response import field
from docs.non_xas import xes

OUT = blind.HERE / "feedback.json"


def sources():
    return (
        blind.sources()
        | field.worker_sources()
        | {
            str(p.relative_to(xes.ROOT)): xes.digest(p)
            for p in (
                Path(__file__).resolve(),
                Path(field.__file__).resolve(),
                blind.RAW,
            )
        }
    )


def solve(n, h, ns):
    z, m, c = blind.PANEL[n]
    target = [
        replace(s, occupation=s.occupation - int(s.label == run.kl.LABELS[h]))
        for s in run.kl.ke._parent(z, c)
    ]
    full = fast.shared_df.SharedDF(z, target, m, ns=ns, corrections=False)
    full.include_breit = True
    full.correction_stack = CorrectionStack(
        se_backend=None, include_vp=False, include_wk_vp=False, include_breit=True
    )
    small = fast.old.vacancy_df.VacancyDF(z, target, m, ns=44, ks=7, corrections=False)
    small._convol_cache = fast.shared_df.EqualGridCache(small.bsp_data)
    initial = small.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160)
    full.seed_orbitals = fast.seed.project_guess(initial, full.bsp_data)
    small._convol_cache.release_shared_banks()
    result = full.solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    t = perf_counter()
    model = field.field.MagneticResponse(result, h)
    baseline = model.unpack(model.chart(), model.chart()[1] * 0.0)[0]
    original = field.auxiliary(result, baseline, m * run.breit.U_ME)
    if original["spinor_sha256"] != run.breit.spinor_hash(
        result.orbitals_by_subshell()
    ):
        raise ArithmeticError("zero rotation mismatch")
    trials = {}
    for key, coupling in (("zero", 0.0), ("half", 0.5), ("full", 1.0)):
        angles, trials[key] = model.solve(coupling=coupling)
    endpoint = field.auxiliary(
        result, model.unpack(model.chart(), angles)[0], m * run.breit.U_ME
    )
    derivative = field.directional(model, angles)
    model.dc.cache.release_shared_banks()
    return dict(
        original=original,
        endpoint=endpoint,
        trials=trials,
        derivative=derivative,
        response_s=perf_counter() - t,
        reference_Ha=model.reference,
        residual=result.residual,
        nucleus=result.solver_diagnostics["_nuclear_profile"],
        update=result.solver_diagnostics["undamped_orbital_update_norm"],
    )


def worker(job):
    start = perf_counter()
    try:
        row = solve(*job)
    except (RuntimeError, ArithmeticError, ValueError) as err:
        row = dict(failure=repr(err))
    print(job, row.get("failure", "ok"), perf_counter() - start, flush=True)
    return row | dict(
        wall_s=perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    start = perf_counter()
    before = sources()
    jobs = [(n, h, ns) for ns in (120, 160) for n in blind.PANEL for h in run.kl.LABELS]
    data = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        for (n, h, ns), row in zip(jobs, pool.map(worker, jobs), strict=True):
            data.setdefault(n, {}).setdefault(str(ns), {})[h] = row
    if before != sources():
        raise ValueError("source drift")
    OUT.write_text(
        json.dumps(
            dict(sources=before, cases=data, wall_s=perf_counter() - start),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )
