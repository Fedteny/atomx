"""Full-pole Ce IV benchmark with projected RPA eigentransforms.

Use precisely the Ce multipole space and ordering. Factor the squared direct
RPA pencil by the same upper-triangular Householder reduction and retain its
full spectrum. Apply the Householder product to the external rows instead of
to an n_ph by n_ph matrix of eigenvectors. All energies are in Hartree.
"""

from __future__ import annotations

import ctypes
import hashlib
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from numba.extending import get_cython_function_address
from scipy.linalg import lapack
from threadpoolctl import threadpool_limits

from atomx.angular.recoupling import l_of_kappa
from atomx.constants import HARTREE_CM1
from atomx.methods import closed_core_gw as gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.methods.mbpt_transitions import DiagonalSelfEnergy
from atomx.numerics.bspline import convol
from docs.branch_physics import ce, ce_ion, ce_joint
from docs.branch_physics import ce_multipole as mp


@njit(cache=True, nogil=True)
def _exchange(bank, x, y, coef, n, order, sym):
    """No GIL while applying the original accumulated-density kernel."""
    d = np.zeros((n, n))
    convol._accumulate_exchange_density_batch(d, x, y, coef, n)
    return convol._convol_case4_t(bank, d, n, order, order, sym)


class _Core(DFSolver):
    """Only multiply independent blocks of a *single* Fock update in parallel.

    In particular the sequential orbital updates and their arithmetic order
    are unchanged. The calling thread alone reads the mutable cache registry.
    """

    def _build_hf_matrix_dbsr(self, target_i, orbitals, skip_pq_exchange=False):
        n, order = self.bsp_data["ns"], self.bsp_data["ksp"]
        if (
            not skip_pq_exchange
            or n < convol.SEMISEPARABLE_DIRECT_NS
            or n
            >= min(
                convol.SEMISEPARABLE_EXCHANGE_NS, convol.SEMISEPARABLE_MIXED_EXCHANGE_NS
            )
            or self.exchange_contraction == "orbital"
        ):
            return super()._build_hf_matrix_dbsr(target_i, orbitals, skip_pq_exchange)
        if not isinstance(self._convol_cache, mp._CommonGrid):
            raise ValueError("common Ce grid required")
        pp, qq, qp = np.zeros((3, n, n))
        seen = {}
        rows = []
        for sh in self.subshells:
            k = sh.kappa
            ix = seen.get(k, 0)
            rows.append(orbitals[k][ix][:2])
            seen[k] = ix + 1
        p, q = (np.ascontiguousarray(t) for t in zip(*rows, strict=True))
        if p.shape != q.shape or p.shape != (len(rows), n):
            raise ValueError("missing radial coefficient")
        ranks = self._angular_k_for_target[target_i]
        pending = {}
        cache = self._convol_cache
        # Submit the three independent contractions for each rank.
        for k in ranks:
            b = self._angular_exchange[target_i, :, k]
            if np.any(b):
                bank = cache.get_rkb_t(k)[0]
                for block, x, y in (("qpqp", q, p), ("pppp", p, p), ("qqqq", q, q)):
                    pending[k, block] = self.pool.submit(
                        _exchange, bank, x, y, b, n, order, x is y
                    )
        # Preserve even the accumulation order of direct and mixed terms.
        for block, src, local, ex in (
            ("pppp", p, pp, pp),
            ("pqpq", q, pp, None),
            ("qpqp", p, qq, qp),
            ("qqqq", q, qq, qq),
        ):
            for k in ranks:
                a = self._angular_direct[target_i, :, k]
                if np.any(a):
                    d = np.zeros((n, order))
                    convol._accumulate_direct_density_batch(
                        d, src, a, target_i, n, order
                    )
                    v = convol._convol_case1_semiseparable_t(
                        *cache.get_coulomb_factors(k, block), d, n, order, order
                    )
                    convol._banded_to_full_add(local, v, n, order, 1.0)
                if (k, block) in pending:
                    ex += pending[k, block].result()
        norm = self._mean_field_divisor(target_i)
        if not norm > 1e-15:
            raise ValueError("require occupied closed core")
        pp = 0.5 * (pp + pp.T) / norm
        qq = 0.5 * (qq + qq.T) / norm
        qp /= norm
        return pp, qq, qp.T.copy(), qp


def _divide(diagonal, off):
    """SciPy Cython LAPACK DSTEVD, including all eigenvectors.

    SciPy 1.15 does not expose DSTEVD through scipy.linalg.lapack. Its
    scipy.linalg.cython_lapack interface takes C int*, including in scipy
    wheels linked against ILP64 BLAS. Use dedicated, validated local arrays
    and the LAPACK-specified V workspace rather than raw vendor symbols.
    """
    d = np.array(diagonal, dtype=np.float64, order="C", copy=True)
    e = np.array(off, dtype=np.float64, order="C", copy=True)
    n = d.size
    if (
        d.ndim != 1
        or not 1 <= n <= 2700
        or e.shape != (n - 1,)
        or not (np.isfinite(d).all() and np.isfinite(e).all())
    ):
        raise ValueError("invalid tridiagonal problem")
    if n == 1:
        return d, np.eye(1)
    addr = get_cython_function_address("scipy.linalg.cython_lapack", "dstevd")
    ci = ctypes.c_int
    integer = ctypes.POINTER(ci)
    real = ctypes.POINTER(ctypes.c_double)
    ref = ctypes.byref
    driver = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_char),
        integer,
        real,
        real,
        real,
        integer,
        real,
        integer,
        integer,
        integer,
        integer,
    )(addr)
    z = np.empty((n, n), order="F")
    work = np.empty(1 + 4 * n + n * n)
    iw = np.empty(3 + 5 * n, dtype=np.intc)
    info = ci()
    driver(
        ref(ctypes.c_char(b"V")),
        ref(ci(n)),
        d.ctypes.data_as(real),
        e.ctypes.data_as(real),
        z.ctypes.data_as(real),
        ref(ci(n)),
        work.ctypes.data_as(real),
        ref(ci(work.size)),
        iw.ctypes.data_as(integer),
        ref(ci(iw.size)),
        ref(info),
    )
    if info.value != 0:
        raise ArithmeticError(f"tridiagonal DSTEVD failed {info.value}")
    return d, z


def _spectral(direct, bare, gap):
    """Return all RPA energies and squared couplings, not full-space vectors."""
    n = len(gap)
    if (
        not 1 <= n <= 2700
        or direct.shape != (n, n)
        or bare.ndim != 2
        or bare.shape[1] != n
        or gap.shape != (n,)
        or not all(t.dtype == np.float64 for t in (gap, bare, direct))
        or not np.all(gap > 0)
        or not all(np.isfinite(t).all() for t in (gap, bare, direct))
    ):
        raise ValueError("invalid real Ce RPA input")
    w = np.sqrt(gap)
    a = np.array(direct, order="F", copy=True)
    a *= 2 * w[:, None]
    a *= w[None, :]
    a.flat[:: n + 1] += gap**2
    x, d, e, tau, info = lapack.dsytrd(a, lower=0, lwork=64 * n, overwrite_a=True)
    if info:
        raise ArithmeticError("RPA tridiagonalization failed")
    right = bare * w
    if n > 1 and len(right):
        # For UPLO=U the QL reflectors fix the last coordinate. Reverse
        # both reflector axes and the first n-1 columns to use DORMQR.
        z, _, info = lapack.dormqr(
            "R",
            "N",
            x[:-1, 1:][::-1, ::-1],
            tau[::-1],
            right[:, -2::-1],
            max(1, len(right)) * 64,
            overwrite_c=True,
        )
        if info:
            raise ArithmeticError("RPA reflector transform failed")
        right[:, -2::-1] = z
    square, u = _divide(d, e)
    if not (np.isfinite(square).all() and square[0] > 0):
        raise ArithmeticError("unstable RPA")
    omega = np.sqrt(square)
    projected = right @ u
    return omega, projected**2 / omega


@njit(cache=True)
def _sum_poles(energy, poles, weights, floor, derivative):
    # Preserve the sign of each pole. Check denominators in the same pass.
    partial = np.empty((len(poles) + 127) // 128)
    for i in range(len(partial)):
        val = 0.0
        for j in range(i * 128, min(len(poles), i * 128 + 128)):
            x = energy - poles[j]
            if abs(x) < floor:
                raise ValueError("resonant second-order self-energy denominator")
            val += weights[j] / (x * x if derivative else x)
        partial[i] = val
    return partial


class _Stream(DiagonalSelfEnergy):
    """Inherit immutable snapshots, branch checks, solver and residue gate."""

    def _sum(self, energy, derivative):
        if np.ndim(energy) != 0 or not np.isrealobj(energy) or not np.isfinite(energy):
            raise ValueError("self-energy energy must be a finite real scalar")
        return float(
            np.sum(
                _sum_poles(
                    float(energy),
                    self.poles_Ha,
                    self.weights_Ha2,
                    self.denominator_floor_Ha,
                    derivative,
                )
            )
        )

    def evaluate(self, energy_Ha):
        return self._sum(energy_Ha, False)

    def derivative(self, energy_Ha):
        return -self._sum(energy_Ha, True)


@njit(cache=True)
def _pack(out, start, i, s, p, q, x, y, angular):
    """Emit signed PP and QQ products directly into a shared pair frame."""
    for t in range(len(i)):
        a = i[t]
        b = a + s[t]
        for j in range(len(angular)):
            large = p[a] * x[b, j]
            small = q[a] * y[b, j]
            if s[t]:
                large += p[b] * x[a, j]
                small += q[b] * y[a, j]
            out[t, start + j] = large * angular[j] + small * angular[j]


def _density(channels, grid):
    """Pair-major storage avoids building the four stacked component arrays."""
    i, s = grid
    if i.ndim != 1 or not len(i) or i.shape != s.shape or min(i.min(), s.min()) < 0:
        raise ValueError("invalid pair grid")
    ns = int((i + s).max() + 1)
    n = sum(len(c.partners) for c in channels)
    out = np.empty((len(i), n))
    offset = 0
    for c in channels:
        if (
            c.angular.shape != (len(c.partners),)
            or len(c.columns) != 2
            or any(
                v.shape != (ns,) or m.shape != (ns, len(c.angular))
                for m, v in zip(c.columns, c.anchor, strict=True)
            )
        ):
            raise ValueError("inconsistent transition channels")
        _pack(out, offset, *grid, *c.anchor, *c.columns, c.angular)
        offset += len(c.partners)
    return out


def _blocks(cache, k, holes, external):
    grid = mp._pair_grid(cache.bsp_data)
    i, s = grid
    kernel = cache.get_rkb(k)[0][i[:, None], i, s[:, None], s]
    # Keep the original GEMM orientations. Requesting Fortran output
    # can change the arithmetic order in the symmetric eigensystem.
    inside = np.ascontiguousarray(_density(holes, grid).T)
    outside = np.ascontiguousarray(_density(external, grid).T)
    potential = kernel @ inside.T
    return inside @ potential, outside @ potential


def _rank(job, cache, eps, occupied, poles, weights):
    rank, holes, gap, external = job
    start = perf_counter()
    matrix, bare = _blocks(cache, rank, holes, [c for _, c, _ in external])
    split = perf_counter()
    omega, full = _spectral(matrix, bare, gap)
    solved = perf_counter()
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


def _solve_one(key, eps, poles, weights, snapshot):
    model = _Stream(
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
    cache = mp._CommonGrid(data)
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
    cap, dimension = mp.budget(data["ns"])
    jobs, dims, lengths = mp._queue(
        occupied, virtual, orbitals, eps, maximum, cap, dimension=dimension
    )
    poles, weights = mp._share(lengths), mp._share(lengths)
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


def solve(ns=120, workers=3):
    """Return the four bound attachment spinors, grid, diagonal and audit.

    With workers > 1 the caller must be a single-threaded Linux process that
    permits child processes. BLAS calls inside the rank loop stay serial.
    build_s and screen_s are sums of per-rank times and overlap. Here
    screen_s includes the streamed external projection and squaring,
    whereas ce_multipole counts those after screen_s. Compare rank_wall_s
    or full wall times, never the two different screen_s fields alone. Use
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
    solver = _Core(
        Z=58, subshells=shells, ns=ns, ks=9, starting_potential="tfda", nuclear="point"
    )
    solver._convol_cache = mp._CommonGrid(solver.bsp_data)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        solver.pool = pool
        core = solver.solve()
        del solver.pool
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
