"""Full-rank direct G0W0 for the fixed Ce IV benchmark.

Factor the *pair representation* rather than building one distinct exchange
operator per pair of hole shells. Use the original cell quadrature including
overlapping supports and every signed large and small component. No SVD,
frequency compression or truncation of residues is used.
"""

from __future__ import annotations

import hashlib
import os
import resource
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh

from atomx.angular.recoupling import l_of_kappa
from atomx.constants import HARTREE_CM1
from atomx.methods import closed_core_gw as gw
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.methods.mbpt_transitions import DiagonalSelfEnergy
from docs.branch_physics import ce, ce_ion, ce_joint


def _indices(n, k):
    i, s = np.nonzero(np.arange(n)[:, None] + np.arange(k) < n)
    return i, s


def _transition(channels, grid):
    """Rows enumerate all allowed partner states in _select order."""
    result = []
    for c in channels:
        blocks = []
        for (i, s), v, u in zip(grid, c.anchor, c.columns, strict=True):
            t = v[i, None] * u[i + s]
            off = s != 0
            t[off] += v[(i + s)[off], None] * u[i[off]]
            blocks.append(t)
        result.append(np.vstack(blocks).T * c.angular[:, None])
    return np.ascontiguousarray(np.vstack(result))


def _kernel(cache, rank, grid):
    def extract(kind, left, right):
        m = cache.get_rkb(rank, kind)[0]
        i, s = grid[left]
        j, t = grid[right]
        return m[i[:, None], j, s[:, None], t]

    return np.block(
        [
            [extract("pppp", 0, 0), extract("pqpq", 0, 1)],
            [extract("qpqp", 1, 0), extract("qqqq", 1, 1)],
        ]
    )


def _blocks(cache, rank, holes, outside):
    bd = cache.bsp_data
    grid = [_indices(bd["ns" + x], bd["ks" + x]) for x in ("p", "q")]
    inner = _transition(holes, grid)
    outer = _transition(outside, grid)
    potential = _kernel(cache, rank, grid) @ inner.T
    return inner @ potential, outer @ potential


def _screen(direct, gap):
    d = np.sqrt(gap)
    direct *= 2 * d[:, None]
    direct *= d[None, :]
    direct.flat[:: len(gap) + 1] += gap**2
    square, rotation = eigh(direct, lower=False, driver="evd", overwrite_a=True)
    if not (square[0] > 0 and np.isfinite(square).all()):
        raise ArithmeticError("unstable RPA")
    omega = np.sqrt(square)
    return omega, d[:, None] * rotation / np.sqrt(omega)[None, :]


def _poles(core, identity):
    """Use only with the freshly solved Ce V reference in solve()."""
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
    cache = gw.ConvolCache(data)
    fields = gw._build_closed_shell_focks(
        core, kappas, cache=cache, potential_mode="VN"
    )
    virtual = []
    for k in kappas:
        start = l_of_kappa(k) + 1 + sum(ka == k for _, ka in occupied)
        _, states = gw._virtual_basis_from_fock(core, k, *fields[k], cutoff, True)
        for n, (p, q, energy) in enumerate(states, start):
            virtual.append((n, k))
            orbitals[n, k], eps[n, k] = (p, q), energy
    if any(key not in virtual or eps[key] >= 0 for key in ce.KEYS):
        raise ArithmeticError("missing Ce attachment")
    gw._check_ph_metric(orbitals, data, core.Z, occupied, virtual)
    intermediate = occupied + tuple(virtual)
    poles, weights = ({a: [] for a in ce.KEYS} for _ in range(2))
    dims = []
    moment = 0.0
    count = 0
    build = solve_s = 0.0
    for k in range(lmax + max(sh.l for sh in core.subshells) + 1):
        start = perf_counter()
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
        if not (min(gap) > 0 and np.isfinite(gap).all()):
            raise ValueError("nonpositive gap")
        external = {}
        for a in ce.KEYS:
            ext = gw._select(a, intermediate, k, 2 * abs(a[1]), orbitals)
            if ext is not None:
                external[a] = ext
                count += len(gaps) * len(ext.partners)
        if len(gap) > 2500 or count > (45_000_000 if data["ns"] >= 120 else 30_000_000):
            raise MemoryError("Ce benchmark budget exceeded")
        matrix, bare = _blocks(cache, k, holes, list(external.values()))
        split = perf_counter()
        build += split - start
        omega, transform = _screen(matrix, gap)
        solve_s += perf_counter() - split
        full = (bare @ transform) ** 2
        before = (bare**2) @ gap
        error = np.max(
            abs(before - full @ omega) / np.maximum(before, np.finfo(float).tiny)
        )
        if not error < 1e-10:
            raise ArithmeticError("direct RPA moment check failed")
        moment = max(moment, float(error))
        row = 0
        for a, c in external.items():
            ev = np.array([eps[b] for b in c.partners])
            sign = np.array([-1 if b in occupied else 1 for b in c.partners])
            poles[a].append((ev[:, None] + sign[:, None] * omega).ravel())
            weights[a].append(full[row : row + len(ev)].ravel())
            row += len(ev)
    models = {
        a: DiagonalSelfEnergy(
            eps[a],
            np.concatenate(poles[a]),
            np.concatenate(weights[a]),
            f"{identity}:direct-G0W0:{a}:L={lmax}:cutoff_Ha={cutoff!r}",
        )
        for a in ce.KEYS
    }
    return (
        {a: orbitals[a] for a in ce.KEYS},
        models,
        dict(
            virtual_count=len(virtual),
            ph_dimensions=dims,
            pole_slots=count,
            max_moment_relative_error=moment,
            build_s=build,
            screen_s=solve_s,
        ),
    )


def solve(ns=50):
    if type(ns) is not int or ns not in (*ce_joint.RADIAL, 120):
        raise ValueError("unregistered radial space")
    lmax, cutoff = ce_joint.LMAX, ce_joint.CUTOFF_HA
    t0, cpu0 = perf_counter(), process_time()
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
    orbs, models, stats = _poles(core, snapshot)
    t2 = perf_counter()
    states, levels = [], []
    for key in ce.KEYS:
        model = models[key]
        e0 = model.reference_energy_Ha
        root = model.solve_dyson((e0 - 0.3, e0 + 0.1))
        levels.append(root.energy_Ha)
        states.append(
            dict(
                key=list(key),
                reference_Ha=e0,
                on_shell_Ha=e0 + model.evaluate(e0),
                energy_Ha=root.energy_Ha,
                shift_Ha=root.shift_Ha,
                residue=root.residue,
                residual_Ha=root.residual_Ha,
                poles=len(model.poles_Ha),
            )
        )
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
        cpu_s=process_time() - cpu0,
        core_s=t1 - t0,
        gw_s=t2 - t1,
        roots_and_scoring_s=t3 - t2,
        process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return orbs, solver.bsp_data, diag, report
