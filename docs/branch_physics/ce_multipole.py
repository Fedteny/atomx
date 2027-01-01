"""Parallel direct G0W0 for Ce IV with a shared equal-order spline grid.

All multipoles and signed angular channels survive. Each process owns one
multipole and its RPA matrix at a time. The work queue schedules the largest
blocks first, with exclusive pole offsets in the original canonical order.
The restricted Ce V ground state and each Dyson solve retain the serial
definition. This solver uses equal P,Q spline spaces only.
"""

from __future__ import annotations

import hashlib
import mmap
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from atomx.angular.recoupling import l_of_kappa
from atomx.constants import HARTREE_CM1
from atomx.methods import closed_core_gw as gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.methods.mbpt_transitions import DiagonalSelfEnergy
from docs.branch_physics import ce, ce_gwfast, ce_ion, ce_joint


def _pair_grid(data):
    if not (
        data["nsp"] == data["nsq"] == data["ns"]
        and data["ksp"] == data["ksq"]
        and np.array_equal(data["tp"], data["t"])
        and np.array_equal(data["bsp_p"], data["bsp_q"])
    ):
        raise ValueError("equal large and small spline grids required")
    return ce_gwfast._indices(data["nsp"], data["ksp"])


class _CommonGrid(gw.ConvolCache):
    """The four Coulomb banks have identical cell integrands on this grid.

    Keep the original contractions and their accumulation order in the SCF
    and virtual Fock build. The canonical cache remains read-only to callers.
    """

    def __init__(self, data):
        _pair_grid(data)
        super().__init__(data)

    def get_rkb(self, k, itype="pppp"):
        if itype not in ("pppp", "pqpq", "qpqp", "qqqq"):
            raise ValueError("unknown radial bank")
        return super().get_rkb(k, "pppp")

    def get_rkb_t(self, k, itype="pppp"):
        if itype not in ("pppp", "pqpq", "qpqp", "qqqq"):
            raise ValueError("unknown radial bank")
        return super().get_rkb_t(k, "pppp")


def _blocks(cache, rank, holes, outside):
    """With a common radial kernel contract (P_i P_j + Q_i Q_j) on each leg."""
    grid = _pair_grid(cache.bsp_data)
    i, s = grid
    kernel = cache.get_rkb(rank, "pppp")[0][i[:, None], i, s[:, None], s]

    def density(channels):
        two = ce_gwfast._transition(channels, (grid, grid))
        a, b = np.split(two, 2, axis=1)
        return a + b

    inner = density(holes)
    outer = density(outside)
    potential = kernel @ inner.T
    return inner @ potential, outer @ potential


def _rank(job, cache, eps, occupied, poles, weights):
    rank, holes, gap, external = job
    start = perf_counter()
    matrix, bare = _blocks(cache, rank, holes, [c for _, c, _ in external])
    split = perf_counter()
    omega, rotation = ce_gwfast._screen(matrix, gap)
    solved = perf_counter()
    full = (bare @ rotation) ** 2
    before = (bare**2) @ gap
    error = float(
        np.max(abs(before - full @ omega) / np.maximum(before, np.finfo(float).tiny))
    )
    if not error < 1e-10:
        raise ArithmeticError("direct RPA moment check failed")
    row = 0
    for a, c, offset in external:
        ev = np.array([eps[b] for b in c.partners])
        sign = np.array([-1 if b in occupied else 1 for b in c.partners])
        term = full[row : row + len(ev)]
        region = slice(offset, offset + term.size)
        poles[a][region] = (ev[:, None] + sign[:, None] * omega).ravel()
        weights[a][region] = term.ravel()
        row += len(ev)
    return dict(
        rank=rank,
        n_ph=len(gap),
        moment_error=error,
        build_s=split - start,
        screen_s=solved - split,
        wall_s=perf_counter() - start,
    )


def _queue(occupied, virtual, orbitals, eps, maximum, cap, *, dimension=2500):
    intermediate = occupied + tuple(virtual)
    lengths = dict.fromkeys(ce.KEYS, 0)
    jobs = []
    dims = []
    for k in range(maximum + 1):
        holes = []
        gaps = []
        for h in occupied:
            c = gw._select(h, virtual, k, 2 * k + 1, orbitals)
            if c is not None:
                holes.append(c)
                gaps.extend(eps[p] - eps[h] for p in c.partners)
        dims.append(len(gaps))
        if not gaps:
            continue
        gap = np.asarray(gaps)
        if not (np.min(gap) > 0 and np.isfinite(gap).all()):
            raise ValueError("nonpositive gap")
        external = []
        for a in ce.KEYS:
            c = gw._select(a, intermediate, k, 2 * abs(a[1]), orbitals)
            if c is not None:
                external.append((a, c, lengths[a]))
                lengths[a] += len(gaps) * len(c.partners)
        if len(gaps) > dimension or sum(lengths.values()) > cap:
            raise MemoryError("Ce benchmark budget exceeded")
        jobs.append((k, holes, gap, external))
    return sorted(jobs, key=lambda row: -len(row[2])), dims, lengths


def _solve_one(key, eps, poles, weights, snapshot):
    model = DiagonalSelfEnergy(
        eps[key],
        poles[key],
        weights[key],
        f"{snapshot}:direct-G0W0:{key}:L={ce_joint.LMAX}:cutoff_Ha={ce_joint.CUTOFF_HA!r}",
    )
    e0 = model.reference_energy_Ha
    root = model.solve_dyson((e0 - 0.3, e0 + 0.1))
    return dict(
        key=list(key),
        reference_Ha=e0,
        on_shell_Ha=e0 + model.evaluate(e0),
        energy_Ha=root.energy_Ha,
        shift_Ha=root.shift_Ha,
        residue=root.residue,
        residual_Ha=root.residual_Ha,
        poles=len(model.poles_Ha),
    )


def _share(lengths):
    """Anonymous fork-shared mapping with disjoint, contiguous target regions."""
    n = sum(lengths.values())
    block = np.frombuffer(mmap.mmap(-1, n * 8), dtype=np.float64)
    rows = {}
    start = 0
    for key, count in lengths.items():
        rows[key] = block[start : start + count]
        start += count
    return rows


def _install(jobs, cache, eps, occupied, poles, weights, snapshot):
    # Set only in fresh fork workers, never expose a global in the caller.
    global _rank_data, _dyson_data
    _rank_data = (jobs, cache, eps, occupied, poles, weights)
    _dyson_data = (eps, poles, weights, snapshot)


def _worker_rank(i):
    jobs, *args = _rank_data
    return _rank(jobs[i], *args)


def _worker_root(key):
    return _solve_one(key, *_dyson_data)


def _parallel(core, snapshot, workers):
    start = perf_counter()
    data = core._bsp_data
    lmax, cutoff = ce_joint.LMAX, ce_joint.CUTOFF_HA
    occupied = tuple((sh.n, sh.kappa) for sh in core.subshells)
    radial = core.orbitals_by_subshell()
    orbitals = {h: radial[h][:2] for h in occupied}
    eps = {
        h: core.orbital_energies[sh.label]
        for h, sh in zip(occupied, core.subshells, strict=True)
    }
    kappas = [k for ell in range(lmax + 1) for k in (ell, -ell - 1) if k]
    cache = _CommonGrid(data)
    fields = gw._build_closed_shell_focks(
        core, kappas, cache=cache, potential_mode="VN"
    )
    virtual = []
    for k in kappas:
        first = l_of_kappa(k) + 1 + sum(ka == k for _, ka in occupied)
        _, states = gw._virtual_basis_from_fock(core, k, *fields[k], cutoff, True)
        for n, (p, q, energy) in enumerate(states, first):
            virtual.append((n, k))
            orbitals[n, k], eps[n, k] = (p, q), energy
    if any(key not in virtual or eps[key] >= 0 for key in ce.KEYS):
        raise ArithmeticError("missing Ce attachment")
    gw._check_ph_metric(orbitals, data, core.Z, occupied, virtual)
    prepared = perf_counter()
    maximum = lmax + max(sh.l for sh in core.subshells)
    # The 132 grid is a separate measured panel. Do not relax the original
    # guards for previous grids or silently drop a rank or high-energy pole.
    cap, dimension = budget(data["ns"])
    jobs, dims, lengths = _queue(
        occupied, virtual, orbitals, eps, maximum, cap, dimension=dimension
    )
    poles, weights = _share(lengths), _share(lengths)
    queued = perf_counter()
    if workers == 1:
        ranks = [_rank(job, cache, eps, occupied, poles, weights) for job in jobs]
        done = perf_counter()
        states = [_solve_one(k, eps, poles, weights, snapshot) for k in ce.KEYS]
    else:
        if len(list(Path("/proc/self/task").iterdir())) != 1:
            raise RuntimeError("start multipole fork pool from a single-thread process")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=_install,
            initargs=(jobs, cache, eps, occupied, poles, weights, snapshot),
        ) as pool:
            ranks = list(pool.map(_worker_rank, range(len(jobs))))
            done = perf_counter()
            states = list(pool.map(_worker_root, ce.KEYS))
    stats = dict(
        virtual_count=len(virtual),
        ph_dimensions=dims,
        pole_slots=sum(lengths.values()),
        max_moment_relative_error=max(r["moment_error"] for r in ranks),
        build_s=sum(r["build_s"] for r in ranks),
        screen_s=sum(r["screen_s"] for r in ranks),
        ranks=ranks,
        workers=workers,
        fields_and_virtual_s=prepared - start,
        queue_s=queued - prepared,
        rank_wall_s=done - queued,
    )
    return {a: orbitals[a] for a in ce.KEYS}, states, stats, done


def budget(ns):
    """Maximum total pole slots and dimension of each individual RPA block."""
    if ns == 132:
        return 50_000_000, 2700
    return (45_000_000 if ns >= 120 else 30_000_000), 2500


def solve(ns=120, workers=3):
    """Return the four bound attachment spinors, grid, diagonal and audit.

    With workers > 1 the caller must be a single-threaded Linux process that
    permits child processes. BLAS calls inside the rank loop stay serial.
    build_s and screen_s are sums of per-rank times and overlap. Use
    rank_wall_s for the elapsed multipole stage, and timing for the whole run.
    The highest-water RSS values for this process and one child are separate.
    """
    if type(ns) is not int or ns not in (*ce_joint.RADIAL, 120, 126, 128, 132):
        raise ValueError("unregistered radial space")
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("require one to six multipole workers")
    if workers > 1 and (
        multiprocessing.current_process().daemon
        or not Path("/proc/self/task").is_dir()
        or len(list(Path("/proc/self/task").iterdir())) != 1
    ):
        raise RuntimeError("require a single-thread Linux process allowed to fork")
    with threadpool_limits(limits=1, user_api="blas"):
        return _run(ns, workers)


def _run(ns, workers):
    lmax, cutoff = ce_joint.LMAX, ce_joint.CUTOFF_HA
    t0, cpu0 = perf_counter(), sum(os.times()[:4])
    load0 = os.getloadavg()[0]
    shells = [
        Subshell(n=i, kappa=ka, occupation=2.0 * abs(ka))
        for i, top in enumerate([0, 1, 2, 2, 1], 1)
        for ell in range(top + 1)
        for ka in (ell, -ell - 1)
        if ka
    ]
    solver = DFSolver(
        Z=58, subshells=shells, ns=ns, ks=9, starting_potential="tfda", nuclear="point"
    )
    solver._convol_cache = _CommonGrid(solver.bsp_data)
    core = solver.solve()
    if not core.converged:
        raise RuntimeError("Xe-like Ce V did not converge")
    t1 = perf_counter()
    identity = hashlib.sha256()
    for name in ("t", "tp", "gr", "grw"):
        identity.update(np.asarray(solver.bsp_data[name]).tobytes())
    orbitals = core.orbitals_by_subshell()
    for sh in shells:
        identity.update(
            repr(
                (sh.n, sh.kappa, sh.occupation, core.orbital_energies[sh.label])
            ).encode()
        )
        for p in orbitals[sh.n, sh.kappa][:2]:
            identity.update(p.tobytes())
    snapshot = f"CeV:Xe:point:DC:ns={ns}:ks=9:{identity.hexdigest()}"
    orbs, states, stats, t2 = _parallel(core, snapshot, workers)
    levels = [s["energy_Ha"] for s in states]
    if np.any(np.diff(levels) <= 0):
        raise ArithmeticError("Ce IV level assignment no longer applies")
    diag = np.repeat(np.array(levels) - min(levels), [2 * abs(k) for _, k in ce.KEYS])
    report = dict(
        ns=ns,
        lmax=lmax,
        cutoff_Ha=cutoff,
        reference=snapshot,
        core_Ha=core.total_energy,
        core_residual=core.residual,
        core_iterations=core.iterations,
        states=states,
        splittings_cm1=(np.diff(levels)[::2] * HARTREE_CM1).tolist(),
        **stats,
        **ce_ion._score(levels),
    )
    t3 = perf_counter()
    report["timing"] = dict(
        load=[load0, os.getloadavg()[0]],
        wall_s=t3 - t0,
        cpu_s=sum(os.times()[:4]) - cpu0,
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        core_s=t1 - t0,
        gw_s=t2 - t1,
        roots_and_scoring_s=t3 - t2,
        process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return orbs, solver.bsp_data, diag, report
