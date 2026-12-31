"""Matched six-element end-to-end benchmark and independent metric checks."""

import argparse
import json
import multiprocessing as mp
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.methods import compact_poles as cp
from atomx.numerics.bspline import radial_seed
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.radial_metric import orbital_distance
from docs.nist_next import speed
from docs.nist_p0 import compare, kl
from docs.nist_response import seed
from docs.nist_spin import breit, qed
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
MODES = ("prior", "compact")
LABELS = tuple(kl.LABELS.values())


def sources():
    return speed.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in map(
            lambda f: Path(f).resolve(),
            [
                __file__,
                cp.__file__,
                radial_seed.__file__,
                seed.__file__,
                compare.HERE / "complete.json",
                qed.HERE / "qed.json",
                qed.HERE / "breit.json",
            ],
        )
    }


def baseline_pair(labels, shells, stacks, cache):
    def pair(a, b):
        return cp.mbpt._mbpt2_pair_contribution(
            a.p,
            a.q,
            a.e,
            a.k,
            b.p,
            b.q,
            b.e,
            b.k,
            stacks,
            list(stacks),
            cache.bsp_data,
            cache,
            multipole_max=None,
            same_ab=False,
        )

    return {
        label: sum(pair(shells[label], b) for b in shells.values())
        / (2 * abs(shells[label].k))
        for label in labels
    }


def contraction(r):
    cache = cp.convol.ConvolCache(r._bsp_data)
    shells, stacks, gram = cp.virtual_basis(r, 11, cache)
    rows = []
    for mode in ("prior", "compact", "compact", "prior"):
        f = baseline_pair if mode == "prior" else cp.particles
        cpu = process_time()
        start = perf_counter()
        d = f(LABELS, shells, stacks, cache)
        rows.append(
            dict(
                mode=mode,
                wall_s=perf_counter() - start,
                cpu_s=process_time() - cpu,
                particle_Ha=d,
            )
        )
        if not all(abs(v - rows[0]["particle_Ha"][k]) < 1e-10 for k, v in d.items()):
            raise ValueError("same-reference particle sum mismatch")
    return dict(gram=gram, runs=rows)


def reference(name):
    """Pair the actual occupied spinors in a separate, untimed verification."""
    before = sources()
    a = kl.neutral(name, 200)
    b, info = seed.solve(name, "neutral")
    raw = a.orbitals_by_subshell()
    other = b.orbitals_by_subshell()
    ws = a._bsp_data
    if (
        not cp.convol.ConvolCache(ws).same_grid(b._bsp_data)
        or raw.keys() != other.keys()
        or (
            a.solver_diagnostics["_nuclear_profile"]
            != b.solver_diagnostics["_nuclear_profile"]
        )
    ):
        raise ValueError("changed state")
    gap = abs(a.total_energy - b.total_energy)
    distances = {}
    for shell in a.subshells:
        k = shell.n, shell.kappa
        if raw[k][2] != other[k][2] or raw[k][2] != 2 * abs(shell.kappa):
            raise ValueError("occupation drift")
        _, S = build_dirac_matrices(200, shell.kappa, a.Z, ws, a._nuclear_potential)
        dist = orbital_distance(
            np.concatenate(raw[k][:2]), np.concatenate(other[k][:2]), S
        )
        de = abs(a.orbital_energies[shell.label] - b.orbital_energies[shell.label])
        if not (0 <= dist < 1e-7 and 0 <= de < 1e-8 and 0 <= gap < 1e-8):
            raise ArithmeticError(f"{name} {k}: {dist=} {de=} {gap=}")
        distances[shell.label] = dict(distance=dist, delta_Ha=de)
    old = compare.read(compare.HERE / "complete.json")["cases"][name]["unclipped"]
    if breit.spinor_hash(raw) != old["spinor_sha256"]:
        raise ValueError("baseline state mismatch")
    out = dict(
        name=name,
        prior=old["spinor_sha256"],
        compact=info["spinor_sha256"],
        energy_delta_Ha=gap,
        orbitals=distances,
        sources=before,
    )
    if before != sources():
        raise ValueError("stale source")
    return out


def neutral(name, mode):
    start = perf_counter()
    if mode == "prior":
        r = kl.neutral(name, 200)
        info = {}
    elif mode == "compact":
        r, info = seed.solve(name, "neutral")
    else:
        raise ValueError("unknown mode")
    split = perf_counter()
    if mode == "prior":
        poles, counts, gram = kl.se.removal_poles(
            r, LABELS, lmax=11, ceiling=np.finfo(float).max
        )
    else:
        poles, counts, gram = cp.removal_poles(r, LABELS, lmax=11)
    done = perf_counter()
    d = dict(
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        counts={str(k): v for k, v in counts.items()},
        gram=gram,
        terms_Ha={h: asdict(poles[l]) for h, l in kl.LABELS.items()},
    )
    cp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    info.update(
        scf_s=split - start,
        poles_s=done - split,
        iterations=r.iterations,
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
    )
    return d, info


def worker(task):
    mode, name, leg = task
    start = perf_counter()
    result = neutral(name, mode) if leg == "neutral" else speed.vacancy((name, leg))
    return result, perf_counter() - start


def compare_poles(d, old):
    if (
        d["counts"] != old["counts"]
        or not 0 <= d["gram"] < 1e-7
        or d["terms_Ha"].keys() != old["terms_Ha"].keys()
    ):
        raise ValueError("changed positive-branch basis")
    drift = []
    for h, row in d["terms_Ha"].items():
        prior = old["terms_Ha"][h]
        if row.keys() != prior.keys() or row["channels"] != prior["channels"]:
            raise ValueError("changed channels")
        drift.extend(abs(x - prior[k]) for k, x in row.items())
    if not all(x < 1e-8 for x in drift):
        raise ArithmeticError(f"pole drift {max(drift)}")
    return max(drift)


def benchmark(mode):
    tasks = [
        (mode, n, leg) for n in reversed(xes.PANEL) for leg in ("neutral", *breit.HOLES)
    ]
    tasks.sort(
        key=lambda t: -(xes.PANEL[t[1]][0] ** 2) * (3 if t[2] == "neutral" else 1)
    )
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        rows = dict(zip(tasks, pool.map(worker, tasks), strict=True))
    frozen = compare.run()
    neutral_ref = compare.read(compare.HERE / "complete.json")["cases"]
    mag = compare.read(qed.HERE / "breit.json")["cases"]
    ref = compare.read(qed.HERE / "qed.json")["cases"]
    predictions = {}
    states = {}
    for n in xes.PANEL:
        (d, info), t = rows[mode, n, "neutral"]
        prior = neutral_ref[n]["unclipped"]
        if mode == "prior" and d != prior:
            raise ValueError("baseline drift")
        info.update(
            wall_s=t,
            max_drift_Ha=compare_poles(d, prior),
            spinor_sha256=d["spinor_sha256"],
            gram=d["gram"],
            terms_Ha=d["terms_Ha"],
        )
        energies = {}
        holes = {}
        for h in breit.HOLES:
            (state, op, hits, misses), elapsed = rows[mode, n, h]
            energies[h], delta = speed.verify_vacancy(
                h, state, op, ref[n]["120"][h], mag[n]["120"]["states"][h]
            )
            holes[h] = dict(
                max_drift_Ha=delta,
                spinor_sha256=state["spinor_sha256"],
                wall_s=elapsed,
                residual=state["residual"],
                update=state["update"],
            )
        bare = compare.old.doublet(
            *[(energies["K"] - energies[h]) * HARTREE_EV for h in ("L2", "L3")]
        )
        pred = predictions[n] = compare.combine(
            bare, compare.parts(d)["beyond_spherical"]
        )
        diff = max(
            abs(v - frozen["energies_eV"]["unclipped"][n][k]) for k, v in pred.items()
        )
        if not diff < 1e-6:
            raise ValueError("photon drift")
        states[n] = dict(neutral=info, holes=holes, max_drift_eV=diff)
    direct = {
        n: compare.old.doublet(*(row["lines"][k]["direct_eV"] for k in xes.LINES))
        for n, row in compare.read(xes.HERE / "nist.json").items()
        if n != "Ne"
    }
    errors, metrics = compare.score(predictions, direct)
    return dict(
        states=states, predictions_eV=predictions, errors_eV=errors, metrics=metrics
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=(*MODES, *xes.PANEL, "pairs"))
    ap.add_argument("path", type=Path)
    a = ap.parse_args()
    before = sources()
    load = os.getloadavg()[0]
    start = perf_counter()
    if a.action in xes.PANEL:
        out = reference(a.action)
    elif a.action == "pairs":
        out = contraction(kl.neutral("Kr", 200))
    else:
        out = benchmark(a.action)
    duration = perf_counter() - start
    if before != sources():
        raise ValueError("source drift")
    record = dict(
        action=a.action,
        load1=[load, os.getloadavg()[0]],
        sources=before,
        pipeline_s=duration,
        peak_child_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        result=out,
    )
    a.path.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
