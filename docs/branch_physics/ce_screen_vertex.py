"""Ce(III) scalar Dyson test with one external screened exchange vertex.

Same TDHF/dipole response on each leg of the matched subtraction. Use the
spin-summed bare exchange contraction on one electronic leg of Sigma,
Hermitize its residue, and keep the entire occupied + virtual internal
spectrum. This does not include a second SOX term, an optical vertex or
satellite intensities. The ordered low solutions are certified only on
their own interval. All unlabelled energies and residuals use Hartree.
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
    ce_speed,
    ce_structure,
    ce_tdhf,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_multid.__file__).with_suffix(".json")
FULL = Path(ce_fd.__file__).with_suffix(".json")
BASIS = "def2-svp"


def _signed_low(f, poles, direct, exchange, lower, upper, n):
    """Low Dyson poles for sym[L(L+K)^T], with a uniform metric bound.

    Write the residue as U U^T - V V^T, U=L+K/2 and V=K/2. The V V^T
    cancellation is essential. On the retained root interval, each
    negative term in I-Sigma' is bounded below by its value at the nearer
    endpoint. The least eigenvalue of the resulting lower-bound matrix
    certifies monotonicity, including in a non-diagonal orbital gauge.
    """
    m = len(f)
    if (
        not 0 < n <= m
        or f.shape != (m, m)
        or poles.ndim != 1
        or direct.shape != (m, len(poles))
        or exchange.shape != direct.shape
        or not np.allclose(f, f.T, atol=1e-11, rtol=0)
        or any(
            not np.isrealobj(x) or not np.isfinite(x).all()
            for x in (f, poles, direct, exchange)
        )
        or np.any((lower < poles) & (poles < upper))
    ):
        raise ValueError("invalid real Dyson operator or pole gap")
    start = np.linalg.eigvalsh(f)
    if not lower < start[0] <= start[n - 1] < upper:
        raise ArithmeticError("low bare energies outside the central interval")
    v = exchange / 2
    u = direct + v
    columns = []
    energies = []
    weights = []
    residuals = []
    for j, x in enumerate(start[:n]):
        for _ in range(16):
            inv = 1 / (x - poles)
            h = f + (u * inv) @ u.T - (v * inv) @ v.T
            e, c = np.linalg.eigh(h)
            y = c[:, j]
            err = float(np.linalg.norm(h @ y - x * y))
            a, b = (y @ u) * inv, (y @ v) * inv
            norm = 1 + a @ a - b @ b
            if not (np.isfinite(norm) and norm > 0):
                raise ArithmeticError("nonpositive quasiparticle norm")
            if err < 1e-12:
                if norm < 1 - 1e-10:
                    raise ArithmeticError("central residue exceeds unity")
                if j == n - 1 and n < m and e[n] - e[j] <= 1e-8:
                    raise ArithmeticError("unresolved low sector")
                break
            x += (e[j] - x) / norm
            if not lower < x < upper:
                raise ArithmeticError("Dyson step crossed pole boundary")
        else:
            raise ArithmeticError("signed Dyson iteration failed")
        columns.append(y)
        energies.append(float(x))
        residuals.append(err)
        weights.append(float(1 / norm))
    if np.any(np.diff(energies) < -1e-11):
        raise ArithmeticError("crossed Dyson roots")
    roots = np.asarray(energies)
    states = np.column_stack(columns)
    near = np.minimum(abs(poles - min(roots)), abs(poles - max(roots)))
    scaled = v / near
    bound = float(1 - np.linalg.eigvalsh(scaled @ scaled.T)[-1])
    if not bound > 0:
        raise ArithmeticError("uncertified Dyson metric on root interval")
    # Check mutual orthogonality in the enlarged signed one-particle space.
    projected = states * np.sqrt(weights)
    gram = projected.T @ projected
    for z, sign in ((u, 1), (v, -1)):
        tail = (projected.T @ z) / (roots[:, None] - poles)
        gram += sign * (tail @ tail.T)
    metric = float(np.max(abs(gram - np.eye(n))))
    if not metric < 1e-8:
        raise ArithmeticError("inconsistent augmented Dyson metric")
    energy, c, report = ce_multid._align(roots, states)
    report.update(
        energies_Ha=energies,
        residual_Ha=residuals,
        residue=weights,
        gap_Ha=[float(lower), float(upper)],
        highest_bare_Ha=float(start[-1]),
        min_margin_Ha=float(min(min(roots) - lower, upper - max(roots))),
        central_metric_lower_bound=bound,
        augmented_metric_error=metric,
        negative_factor_trace_Ha2=float(np.vdot(v, v)),
    )
    return energy, c, report


def _poles(mf, active, bath):
    """D2 blocks for the response, all external orbitals and internal lines."""
    t = perf_counter()
    split = bath is not None
    canonical = 0.0
    if split:
        ce_response._spaces(mf, active)
        mf, labels, canonical = ce_modes.canonical(mf)
    occ, vir, gaps = ce_response._spaces(mf, active)
    no, nv = gaps.shape
    nmo = no + nv
    n = active.shape[1]
    na = mf.with_df.get_naoaux()
    nf = 0 if bath is None else len(bath)
    total = gaps.size + nf
    if nmo != mf.mol.nao or nmo > 173 or n > 36 or gaps.size > 6360 or nf > 480:
        raise MemoryError("registered complete SVP response only")
    size = ce_tdhf._budget(gaps.size, na + nf, nmo, n)
    size += 8 * (6 * total**2 + 15 * n * nmo * total)
    if size > 11 * 1024**3:
        raise MemoryError("exchange vertex workspace exceeds 11 GiB")
    eps = np.r_[mf.mo_energy[mf.mo_occ == 2], mf.mo_energy[mf.mo_occ == 0]]
    stiffness, field, il, freq = ce_modes.exterior(
        mf, bath, 0.75 if split else None, split
    )
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active, field)
    plus, minus = ce_tdhf._blocks(
        mf.with_df, occ, vir, gaps, ph[:na], include_minus=True
    )
    charge = ph[na:]
    pair = source[:, :, n:]
    direct, ka, kb = ce_gamma._vertices(mf.with_df, occ, vir, pair[:na], ph[:na])
    ext = pair[na:].transpose(1, 2, 0)
    pl = np.zeros(gaps.size, int)
    if split:
        pl = (labels[mf.mo_occ == 2, None] ^ labels[mf.mo_occ == 0]).ravel()
    leakage = max(
        ce_gamma._check(plus, pl, pl),
        ce_gamma._check(minus, pl, pl),
        ce_gamma._check(charge, il, pl),
        ce_gamma._check(stiffness, il, il),
    )
    occupied = np.arange(nmo) < no
    poles = np.empty(nmo * total)
    left = np.empty((n, len(poles)))
    exchange = np.empty_like(left)
    start = 0
    blocks = []
    static = np.zeros((n, n))
    for ir in np.unique(np.r_[il, pl]):
        i = np.flatnonzero(pl == ir)
        b = np.flatnonzero(il == ir)
        w, p, q, mu, err = ce_modes.solve(
            plus[np.ix_(i, i)],
            minus[np.ix_(i, i)],
            charge[np.ix_(b, i)],
            stiffness[np.ix_(b, b)],
        )
        pos, l, k = ce_gamma._sector_poles(
            p,
            q,
            mu,
            w,
            eps,
            occupied,
            direct[:, :, i],
            ka[:, :, i],
            kb[:, :, i],
            ext[:, :, b],
        )
        stop = start + len(pos)
        poles[start:stop] = pos
        left[:, start:stop] = l
        exchange[:, start:stop] = k
        static += (l * (np.where(occupied, 1.0, -1.0)[:, None] / w).ravel()) @ l.T
        blocks.append(dict(count=len(w), lowest_Ha=float(min(w)), residual=float(err)))
        start = stop
    if start != len(poles):
        raise ArithmeticError("incomplete coupled modes")
    del plus, minus, direct, ka, kb, source, pair, ph
    coh, sex, _ = ce_tdhf.terms(mf, active, bath=bath)
    closure = float(np.max(abs(static - coh - sex)))
    if not closure < 1e-10:
        raise ArithmeticError("independent direct static limit failed")
    lowest = min(r["lowest_Ha"] for r in blocks)
    gap = (max(eps[:no]) - lowest, min(eps[no:]) + lowest)
    report = dict(
        blocks=blocks,
        n_ph=gaps.size,
        n_bath=nf,
        n_poles=len(poles),
        n_external=n,
        estimated_workspace_bytes=size,
        static_residual_Ha=closure,
        max_offblock_norm=leakage,
        canonical_residual=canonical,
        bath_frequency_Ha=freq,
        wall_s=perf_counter() - t,
    )
    return (poles, left, exchange, *gap), report


def _endpoint(gas, mf, bath, shells):
    _, c, _, projection = ce_project.project(gas, mf)
    active, dress = ce_host.dress(mf, c)
    large, audit = ce_multid._expand(mf, active, shells[0])
    complete = c
    for shell in shells:
        complete, _ = ce_multid._expand(mf, complete, shell)
    if complete.shape[1] != 36 or large.shape[1] != 17:
        raise ValueError("unexpected external subspace")
    fock = mf.get_fock()
    rows = {}
    modes = {}
    spaces = {}
    for frame, dims in [(large, (12, 17)), (complete, (36,))]:
        f = frame.T @ fock @ frame
        args, report = _poles(mf, frame, bath)
        modes[str(len(f))] = report
        positions, left, k, lo, hi = args
        for dim in dims:
            x = frame[:, :dim]
            h0 = f[:dim, :dim]
            for method in ("static", "dynamic", "vertex"):
                key = f"{method}{dim}"
                t = perf_counter()
                if method == "static":
                    h, u, info = ce_multid._reduce(h0, 12)
                elif method == "dynamic":
                    h, u, info = ce_multid._roots(h0, positions, left[:dim], lo, hi, 12)
                else:
                    h, u, info = _signed_low(
                        h0, positions, left[:dim], k[:dim], lo, hi, 12
                    )
                rows[key] = h, x @ u
                spaces[key] = dict(
                    info,
                    levels_Ha=np.linalg.eigvalsh(h).tolist(),
                    wall_s=perf_counter() - t,
                )
                print(
                    "ghost" if bath is None else "cluster",
                    key,
                    info.get("central_metric_lower_bound"),
                    spaces[key]["wall_s"],
                    flush=True,
                )
        del args, positions, left, k
    return rows, dict(
        reference=ce_joint._audit(mf, ce_oxygen.AUX),
        projection=projection,
        dress=dress,
        extra_d=audit,
        spaces=spaces,
        modes=modes,
    )


def identity():
    source = ce_multid.identity()
    source.update(
        baseline="727b75bc568120ea5482e6e3fab5bdb4510ff8c0",
        external_dimensions=[12, 17, 36],
        scalar_f_shell_counts=[1, 3],
        oxygen_basis=BASIS,
    )
    for filename in (__file__, ce_multid.__file__, BASE, ce_fd.__file__, FULL):
        p = Path(filename).resolve()
        source["sha256"][str(p.relative_to(BASE.parents[2]))] = ce_structure.sha(p)
    return source


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin two cores with single-thread libraries")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    old = json.loads(BASE.read_bytes())
    full = json.loads(FULL.read_bytes())
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        ion = pool.submit(ce_gwfast.solve, 120)
        shape = ce_angles.geometry("B_dir")
        g, r, initial = ce_joint._initial(shape, BASIS)
        gas, ref = (ce_joint._reference(z, ce_oxygen.AUX) for z in (g, r))
        del g, r
        ghost, _, _ = ce_oxygen._ghost(gas, ref)
        host, bath, polarization = ce_modes.polarize(ref, 0.75, geometry=shape)
        cg = ce_project.project(gas, host)[0]
        fs, energies = ce_fd.higher_f(gas, cg)
        shells = [c for c, _ in ce_multid._channels(gas, cg)] + fs
        orbs, bsp, diag, report = ion.result()
    check = ce_speed.check_ion(report, old["ion"])
    joined = perf_counter() - t
    load.append(os.getloadavg()[0])
    print("ground and GW", joined, flush=True)
    left, lr = _endpoint(gas, ghost, None, shells)
    load.append(os.getloadavg()[0])
    right, rr = _endpoint(gas, host, bath, shells)
    bands = {}
    for key, (h, active) in right.items():
        op = h - left[key][0]
        target = np.diag(diag) + ce_project.lift(op, orbs, bsp)
        bands[key] = dict(
            ce_vertex._bands(host, active, orbs, bsp, target),
            increment_cm1=ce_host._summary(op),
        )
    refs = old["results"][BASIS]["bands"]
    checks = dict(
        static12=refs["dressed"],
        dynamic12=refs["dynamic12"],
        dynamic17=refs["dynamic17"],
        static36=full["results"][BASIS]["bands"]["f3d3"],
    )
    for key, base in checks.items():
        for name, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            if not np.max(abs(np.subtract(base[name], bands[key][name]))) < tol:
                raise ArithmeticError(f"mismatched historical {key} {name}")
    obs = ce_vertex.score(report, db)
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    for key, b in bands.items():
        b.update(ce_precision.score(b["bands_cm1"], obs, studies))
        print(key, b["bands_cm1"][:2], flush=True)
    load.append(os.getloadavg()[0])
    if source != identity():
        raise RuntimeError("input changed during response")
    return dict(
        source=source,
        ion=report,
        check_ion=check,
        gas=ce_joint._audit(gas, ce_oxygen.AUX),
        ghost=lr,
        cluster=rr,
        bands=bands,
        studies=studies,
        initial=initial,
        polarization=polarization,
        f_levels_Ha=energies,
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
