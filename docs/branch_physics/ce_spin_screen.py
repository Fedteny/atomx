"""Spin recoupling of electronic attachment self-energies at fixed outer dipoles.

The exterior contributes its stationary RHF potential only. The spin model
propagates independent electronic TDHF singlets and triplets coupled via
two antisymmetrized vertices. The half factor removes duplicate ordered
2p1h and 2h1p pairs in the bare limit. Away from that limit this is a
mode-coupling approximation, without ladder recoupling or a photon vertex.
No screened, static or bare correction is added to another self-energy.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_angles,
    ce_fd,
    ce_gamma,
    ce_gwfast,
    ce_host,
    ce_joint,
    ce_modes,
    ce_multid,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_response,
    ce_screen_vertex,
    ce_speed,
    ce_structure,
    ce_tdhf,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_screen_vertex.__file__).with_suffix(".json")


def _clamped(mf, active, bath):
    """Electronic poles with the same HF propagators in both spin channels."""
    t = perf_counter()
    split = bath is not None
    # Check the stationary background without feeding any dynamical exterior
    # charge into a half-weighted electron pair. A dipole is distinguishable.
    ce_modes.exterior(mf, bath, 0.75 if split else None, split)
    canonical = 0.0
    if split:
        ce_response._spaces(mf, active)
        mf, labels, canonical = ce_modes.canonical(mf)
    occ, vir, gaps = ce_response._spaces(mf, active)
    no, nv = gaps.shape
    nmo = no + nv
    n = active.shape[1]
    na = mf.with_df.get_naoaux()
    if nmo != mf.mol.nao or nmo > 173 or n > 36 or gaps.size > 6360:
        raise MemoryError("complete SVP spin response only")
    size = ce_tdhf._budget(gaps.size, na, nmo, n)
    size += 8 * (6 * gaps.size**2 + 18 * n * nmo * gaps.size)
    if size > 11 * 1024**3:
        raise MemoryError("spin workspace exceeds 11 GiB")
    eps = np.r_[mf.mo_energy[mf.mo_occ == 2], mf.mo_energy[mf.mo_occ == 0]]
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active, None)
    plus, minus = ce_tdhf._blocks(mf.with_df, occ, vir, gaps, ph, include_minus=True)
    j, ka, kb = ce_gamma._vertices(mf.with_df, occ, vir, source[:, :, n:], ph)
    pl = np.zeros(gaps.size, int)
    if split:
        pl = (labels[mf.mo_occ == 2, None] ^ labels[mf.mo_occ == 0]).ravel()
    errors = []
    count = nmo * gaps.size
    singlet = np.empty(count)
    triplet = np.empty(count)
    direct, ks, kt = np.empty((3, n, count))
    blocks = []
    static = np.zeros((n, n))
    occupied = np.arange(nmo) < no
    for spin in ("singlet", "triplet"):
        if spin == "triplet":
            # Both spin sectors share A-B. A+B loses only 4(ia|jb).
            plus -= 4 * (ph.T @ ph)
        errors.extend([ce_gamma._check(a, pl, pl) for a in (plus, minus)])
        start = 0
        for ir in np.unique(pl):
            i = np.flatnonzero(pl == ir)
            w, p, q, mu, res = ce_modes.solve(
                plus[np.ix_(i, i)],
                minus[np.ix_(i, i)],
                np.zeros((0, len(i))),
                np.zeros((0, 0)),
            )
            pos, l, k = ce_gamma._sector_poles(
                p,
                q,
                mu,
                w,
                eps,
                occupied,
                j[:, :, i],
                ka[:, :, i],
                kb[:, :, i],
                np.empty((n, nmo, 0)),
            )
            stop = start + len(pos)
            if spin == "singlet":
                singlet[start:stop] = pos
                direct[:, start:stop] = l
                ks[:, start:stop] = k
                static += (
                    l * (np.where(occupied, 1.0, -1.0)[:, None] / w).ravel()
                ) @ l.T
            else:
                # Three equivalent triplet components. No charge term.
                triplet[start:stop] = pos
                kt[:, start:stop] = k
            start = stop
            blocks.append(
                dict(spin=spin, size=len(w), min_Ha=float(min(w)), residual=res)
            )
        if start != count:
            raise ArithmeticError("lost spin mode")
    del j, ka, kb, plus, minus, ph, source
    coh, sex, _ = ce_tdhf.terms(mf, active, bath=None)
    closure = float(np.max(abs(static - coh - sex)))
    if not closure < 1e-10:
        raise ArithmeticError("frozen bath static identity failed")
    ws, wt = [
        min(x["min_Ha"] for x in blocks if x["spin"] == s)
        for s in ("singlet", "triplet")
    ]
    gap_s = (max(eps[:no]) - ws, min(eps[no:]) + ws)
    gap_st = (max(eps[:no]) - min(ws, wt), min(eps[no:]) + min(ws, wt))
    return (singlet, direct, ks, triplet, kt), dict(
        blocks=blocks,
        n_ph=gaps.size,
        n_internal=nmo,
        per_spin_pole_count=count,
        gap_s_Ha=gap_s,
        gap_st_Ha=gap_st,
        canonical_error=canonical,
        offblock=max(errors),
        estimated_workspace_bytes=size,
        static_error_Ha=closure,
        wall_s=perf_counter() - t,
    )


def _paired(singlet, direct, ks, triplet, kt):
    """Positive factors for a fixed external spin with a closed-shell core."""
    if (
        direct.shape != ks.shape
        or direct.shape != kt.shape
        or direct.ndim != 2
        or singlet.shape != triplet.shape
        or singlet.shape != (direct.shape[1],)
    ):
        raise ValueError("inconsistent spin mode counts")
    return np.r_[singlet, triplet], np.column_stack(
        ((direct + ks) / np.sqrt(2.0), np.sqrt(1.5) * kt)
    )


def _endpoint(gas, mf, bath, shells):
    _, c, _, projection = ce_project.project(gas, mf)
    for shell in shells:
        c, _ = ce_multid._expand(mf, c, shell)
    if c.shape[1] != 36:
        raise ValueError("incomplete scalar Ce space")
    args, report = _clamped(mf, c, bath)
    ps, d, k, _, _ = args
    f = c.T @ mf.get_fock() @ c
    spaces = {}
    results = {}
    for mode in ("static", "dynamic", "vertex", "paired"):
        t = perf_counter()
        if mode == "static":
            h, u, info = ce_multid._reduce(f, 12)
        elif mode == "dynamic":
            h, u, info = ce_multid._roots(f, ps, d, *report["gap_s_Ha"], 12)
        elif mode == "vertex":
            h, u, info = ce_screen_vertex._signed_low(
                f, ps, d, k, *report["gap_s_Ha"], 12
            )
        else:
            poles, factors = _paired(*args)
            h, u, info = ce_multid._roots(f, poles, factors, *report["gap_st_Ha"], 12)
            # Verify the full positive-metric star vectors, including all
            # auxiliary amplitudes, separately from polar reduction.
            roots = np.array(info["energies_Ha"])
            states = []
            for j, x in enumerate(roots):
                a = f + (factors / (x - poles)) @ factors.T
                y = np.linalg.eigh(a)[1][:, j]
                states.append(y * np.sqrt(info["residue"][j]))
            q = np.column_stack(states)
            gram = q.T @ q
            for start in range(0, len(poles), 65536):
                i = slice(start, start + 65536)
                tail = (q.T @ factors[:, i]) / (roots[:, None] - poles[i])
                gram += tail @ tail.T
            err = float(np.max(abs(gram - np.eye(12))))
            if not err < 1e-8:
                raise ArithmeticError("inconsistent spin-resolved metric")
            info.update(augmented_metric_error=err)
        spaces[mode] = dict(
            info, levels_Ha=np.linalg.eigvalsh(h).tolist(), wall_s=perf_counter() - t
        )
        results[mode] = h, c @ u
        print(
            "ghost" if bath is None else "cluster",
            mode,
            spaces[mode]["wall_s"],
            flush=True,
        )
    return results, dict(
        reference=ce_joint._audit(mf, ce_oxygen.AUX),
        projection=projection,
        response=report,
        spaces=spaces,
    )


def identity():
    s = ce_screen_vertex.identity()
    s.update(
        outer_response="clamped at RHF",
        external_dimensions=[36],
        scalar_d_shell_counts=[3],
        scalar_f_shell_counts=[3],
    )
    for file in (BASE, Path(__file__).resolve()):
        s["sha256"][str(file.relative_to(BASE.parents[2]))] = ce_structure.sha(file)
    return s


def run(db):
    s = identity()
    if len(s["affinity"]) != 2 or set(s["threads"].values()) != {"1"}:
        raise RuntimeError("two CPU cores and one thread per worker")
    refdata = json.loads(BASE.read_bytes())
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        ion = pool.submit(ce_gwfast.solve, 120)
        shape = ce_angles.geometry("B_dir")
        g, r, _ = ce_joint._initial(shape, ce_screen_vertex.BASIS)
        gas, ref = (ce_joint._reference(z, ce_oxygen.AUX) for z in (g, r))
        del g, r
        ghost, _, _ = ce_oxygen._ghost(gas, ref)
        host, bath, pol = ce_modes.polarize(ref, 0.75, geometry=shape)
        cg = ce_project.project(gas, host)[0]
        fs, _ = ce_fd.higher_f(gas, cg)
        shells = [c for c, _ in ce_multid._channels(gas, cg)] + fs
        orbs, bsp, diag, report = ion.result()
    check = ce_speed.check_ion(report, refdata["ion"])
    joined = perf_counter() - t
    print("ground and GW", joined, flush=True)
    load.append(os.getloadavg()[0])
    left, lr = _endpoint(gas, ghost, None, shells)
    load.append(os.getloadavg()[0])
    right, rr = _endpoint(gas, host, bath, shells)
    for name in ("static", "dynamic", "vertex"):
        a = lr["spaces"][name]["levels_Ha"]
        b = refdata["ghost"]["spaces"][name + "36"]["levels_Ha"]
        if not np.max(abs(np.subtract(a, b))) < 1e-10:
            raise ArithmeticError("unmatched ghost spectrum")
    bands = {}
    for key, (h, active) in right.items():
        op = h - left[key][0]
        target = np.diag(diag) + ce_project.lift(op, orbs, bsp)
        bands[key] = dict(
            ce_vertex._bands(host, active, orbs, bsp, target),
            increment_cm1=ce_host._summary(op),
        )
    for key, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        old = refdata["bands"]["static36"][key]
        if not np.max(abs(np.subtract(bands["static"][key], old))) < tol:
            raise ArithmeticError("changed static Hamiltonian")
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    obs = ce_vertex.score(report, db)
    for k, y in bands.items():
        y.update(ce_precision.score(y["bands_cm1"], obs, studies))
        print(k, y["bands_cm1"][:2], flush=True)
    load.append(os.getloadavg()[0])
    if identity() != s:
        raise RuntimeError("source changed")
    return dict(
        source=s,
        ion=report,
        check_ion=check,
        polarization=pol,
        ghost=lr,
        cluster=rr,
        bands=bands,
        studies=studies,
        load=load,
        load_ok=max(load) < 16,
        through_ground_and_gw_s=joined,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
