"""Fresh four-centre exterior and occupied-block ghost, on the CeO8 D2 path.

Tiles keep every inter-ion element, including both exchange orientations.
The free ghost has neither a reaction field nor a projector penalty.
Do not apply the block solver to symmetry-broken samples.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from docs.branch_physics import (
    ce_aimp,
    ce_compensation,
    ce_environment,
    ce_field_fast,
    ce_ground,
    ce_highfield,
    ce_interion,
    ce_joint,
    ce_oxygen,
    ce_quickfield,
    ce_tile_ghost,
)


def tiles(points):
    """Cost balance K before J, with at most eight columns per task."""
    tasks = []
    for i, a, b, weight in ce_interion._plan(points, True):
        for lo in range(a, b, 8):
            for exchange in (True, False):
                tasks.append((i, lo, min(b, lo + 8), weight, exchange))
    return sorted(tasks, key=lambda t: (t[1] - t[2]) * (2 if t[-1] else 1))


def direct(m, o, p, points, workers):
    from pyscf.scf import jk

    ns = o.nbas // len(points)
    na = o.nao // len(points)
    if not (
        1 <= workers <= 6
        and np.array_equal(o.atom_coords(), points)
        and np.array_equal(
            o.aoslice_by_atom(),
            np.array(
                [
                    [i * ns, (i + 1) * ns, i * na, (i + 1) * na]
                    for i in range(len(points))
                ]
            ),
        )
        and p.shape == (o.nao, o.nao)
        and np.isrealobj(p)
        and np.linalg.norm(p - p.T) < 1e-11
    ):
        raise ValueError("incompatible exterior or density")
    # A symmetric matrix can still mix different irreps.
    _, dual, labels = ce_ground._basis(o)
    if not np.linalg.norm((dual.T @ p @ dual)[labels[:, None] != labels]) < 1e-9:
        raise ValueError("exterior density breaks D2")
    tasks = tiles(points)

    def one(t):
        i, lo, hi, w, x = t
        sl = (ns * i, ns * (i + 1), ns * lo, ns * hi)
        d = p[na * i : na * (i + 1), na * lo : na * hi]
        if x:
            return -w * jk.get_jk(
                (m, o, o, m),
                d.copy(),
                scripts="ijkl,jk->il",
                shls_slice=(0, m.nbas, *sl, 0, m.nbas),
            )
        return (
            2
            * w
            * jk.get_jk(
                (o, o, m, m),
                d.T.copy(),
                scripts="ijkl,ji->kl",
                aosym="s2kl",
                hermi=1,
                shls_slice=(*sl, 0, m.nbas, 0, m.nbas),
            )
        )

    v = np.zeros((2, m.nao, m.nao))
    with ThreadPoolExecutor(workers) as pool:
        for t, r in zip(tasks, pool.map(one, tasks), strict=True):
            v[int(t[-1])] += r
    c, sc, labels = ce_ground._basis(m)
    z = c.T @ v @ c
    z[:, labels[:, None] != labels] = 0
    v = sc @ z @ sc.T
    return (v + v.transpose(0, 2, 1)) * 0.5, len(tasks)


def jk_blocks(frame, occ):
    """One-spin factors, J source from the already projected diagonal legs."""

    def sector(a):
        n = len(occ[a])
        k = np.zeros((n, n))
        rho = np.zeros(frame.blocks[a, a].shape[1])
        for b, u in enumerate(occ):
            if u.shape[1]:
                z = (frame.blocks[a, b].reshape(-1, len(u)) @ u).reshape(n, -1)
                k += z @ z.T
                if b == a:
                    rho = np.einsum("ipj,ij->p", z.reshape(n, -1, u.shape[1]), u)
        return rho, k

    source, k = zip(*frame.pool.map(sector, range(4)), strict=True)
    rho = sum(source)

    def add_j(a):
        return 2 * np.einsum("ipj,p->ij", frame.blocks[a, a], rho) - k[a]

    return list(frame.pool.map(add_j, range(4)))


def solve_ghost(mf, seed, frame, pending):
    """Affine DIIS entirely in orthonormal irrep blocks. Recheck all AOs."""
    from pyscf import lib

    start = perf_counter()
    sc, c = frame.sc, frame.c
    d = 0.5 * sc.T @ seed @ sc
    core = pending.result()
    # A fixed ghost has no reaction field. Bind one immutable h to this
    # private reference for the independent AO audit and projections.
    core.flags.writeable = False
    mf.get_hcore = lambda: core
    h = c.T @ core @ c
    if not (
        mf.mol.nelectron == 26
        and list(mf.mol.atom_charges()) == [30] + 8 * [0]
        and np.linalg.norm(d[frame.off]) < 1e-9
        and np.linalg.norm(h[frame.off]) < 1e-9
        and np.linalg.norm(d @ d - d) < 1e-9
        and abs(d.trace() - 13) < 1e-9
    ):
        raise ValueError("require a symmetric CeIV ghost and rank-13 projector")
    a = [h[sl, sl] for sl in frame.parts]
    diis = mf.DIIS(mf)
    diis.space = mf.diis_space
    occ = []
    for sl in frame.parts:
        e, u = np.linalg.eigh(d[sl, sl])
        occ.append(np.ascontiguousarray(u[:, e > 0.5]))
    lower = [np.tril_indices(len(z), -1) for z in a]
    sizes = np.cumsum([z.size for z in a])[:-1]
    previous = np.inf
    for step in range(mf.max_cycle):
        v = jk_blocks(frame, occ)
        f = [x + y for x, y in zip(a, v, strict=True)]
        p = [u @ u.T for u in occ]
        energy = mf.energy_nuc() + sum(
            np.sum((x + y) * r) for x, y, r in zip(a, f, p, strict=True)
        )
        fp = [z @ r for z, r in zip(f, p, strict=True)]
        err = np.sqrt(8) * np.concatenate(
            [(z - z.T)[ix] for z, ix in zip(fp, lower, strict=True)]
        )
        if (
            abs(energy - previous) < mf.conv_tol
            and np.linalg.norm(err) < mf.conv_tol_grad
        ):
            mf.cycles = step
            break
        previous = energy
        flat = lib.diis.DIIS.update(
            diis, np.concatenate([z.ravel() for z in f]), xerr=err
        )

        def eig(t):
            x, z = t
            return np.linalg.eigh(x.reshape(z.shape))

        ev, cols = zip(
            *frame.pool.map(eig, zip(np.split(flat, sizes), a, strict=True)),
            strict=True,
        )
        e = np.concatenate(ev)
        order = np.argsort(e, kind="stable")
        gap = e[order[13]] - e[order[12]]
        if not gap > 0:
            raise ArithmeticError("ungapped ghost")
        occ = [
            np.ascontiguousarray(u[:, x <= e[order[12]]])
            for x, u in zip(ev, cols, strict=True)
        ]
    else:
        raise ArithmeticError("ghost did not converge")
    mf.mo_coeff = np.column_stack(
        [c[:, sl] @ u for sl, u in zip(frame.parts, cols, strict=True)]
    )[:, order]
    mf.mo_energy = e[order]
    mf.mo_occ = np.zeros_like(e)
    mf.mo_occ[:13] = 2
    mf.converged, mf.e_tot = True, float(energy)
    dm = mf.make_rdm1()
    block = np.zeros_like(d)
    for sl, z in zip(frame.parts, v, strict=True):
        block[sl, sl] = z
    check = sc @ block @ sc.T
    t = perf_counter()
    j, k = ce_quickfield.audit_jk(
        mf.with_df._cderi, dm, mf.mo_coeff[:, :13], frame.pool
    )
    elapsed = perf_counter() - t
    err = np.linalg.norm(j - 0.5 * k - check)
    delta = abs(mf.energy_tot(dm=dm, h1e=core, vhf=j - 0.5 * k) - mf.e_tot)
    ref = ce_highfield._view(mf, dm, j, k)
    # The affine iterate supplies occupied directions. Check the physical
    # gap independently of the extrapolated eigenvalues.
    mo = mf.mo_coeff.T @ ref.get_fock() @ mf.mo_coeff
    actual = float(
        np.linalg.eigvalsh(mo[13:, 13:])[0] - np.linalg.eigvalsh(mo[:13, :13])[-1]
    )
    if not actual > 0:
        raise ArithmeticError("ghost AO Fock inversion")
    diag = ce_joint._audit(ref, mf.with_df.auxbasis)
    diag["ao_gap_Ha"] = actual
    if not (err < 1e-8 and delta < 1e-8 and diag["gradient_Ha"] < mf.conv_tol_grad):
        raise ArithmeticError(f"ghost full AO audit {err}, {delta}, {diag}")
    diag.update(
        scf_s=t - start,
        ao_audit_s=elapsed,
        fock_error_Ha=float(err),
        energy_error_Ha=float(delta),
        total_s=perf_counter() - start,
    )
    return ref, diag


def field(m, shape, basis, count, workers):
    """Return the penetration, negative K, joint and independent penalties.

    Both J and K use the joint density. The independent penalty is supplied
    only for a controlled ablation. The surrounding lattice already includes
    the oxygen monopoles. No additional fitted interaction or dipole.
    """
    from pyscf import gto

    start = perf_counter()
    if (
        count not in (8, 32, 64)
        or m.nao > 800
        or not np.allclose(m.atom_coords()[1:], shape[4][:8], atol=1e-10, rtol=0)
    ):
        raise ValueError("unregistered cage or exterior size")
    points = ce_aimp.centers(shape, count)
    o, p, b, b0, info = ce_interion.exterior(shape, basis, points)
    v = gto.intor_cross("int1e_ovlp", m, o)
    penalty = v @ b @ v.T
    old = v @ b0 @ v.T
    # Oxygen charge -2 plus the original point-charge contribution cancel.
    # Electrons see 2J-10/r and nuclei the opposite potential.
    mono = m.intor("int1e_grids", hermi=1, grids=points).sum(axis=0)
    xyz = m.atom_coords()
    nuclear = 10 * np.sum(1 / cdist(xyz, points), axis=1)
    for i, x in enumerate(xyz):
        with o.with_rinv_origin(x):
            nuclear[i] -= 2 * np.einsum("ij,ij", o.intor_symmetric("int1e_rinv"), p)
    enuc = float(m.atom_charges() @ nuclear)
    prepared = perf_counter()
    (j, k), jobs = direct(m, o, p, points, workers)
    direct_s = perf_counter() - prepared
    ops = np.stack([j - 10 * mono, k, penalty, old])
    ops = 0.5 * (ops + ops.transpose(0, 2, 1))
    if not (
        np.isfinite(enuc)
        and np.isfinite(ops).all()
        and np.linalg.eigvalsh(k)[-1] < 1e-9
        and np.linalg.eigvalsh(penalty)[0] > -1e-9
    ):
        raise ArithmeticError("invalid exchange or penalty sign")
    info.update(
        prep_s=prepared - start,
        direct_s=direct_s,
        wall_s=perf_counter() - start,
        chunks=jobs,
        nuclear_Ha=enuc,
        workers=workers,
        operator_sha256=hashlib.sha256(ops.tobytes()).hexdigest(),
    )
    return ops, enuc, info


def _solve(shape, basis, aux, op, nuc, workers, pool):
    from pyscf import df, gto

    t0 = perf_counter()
    m = ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
    m.max_memory = 12000
    host = ce_ground._reference(m)
    host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O": aux}
    size = ce_highfield.budget(
        m.nao, df.addons.make_auxmol(m, host.with_df.auxbasis).nao, 480
    )
    if m.nao > 450 or size > 7 * 1024**3:
        raise MemoryError("single-field crossover budget")
    ghost = ce_ground._reference(
        gto.M(
            atom=[("Ce", m.atom_coord(0))]
            + [("ghost-O", x) for x in m.atom_coords()[1:]],
            unit="bohr",
            charge=4,
            ecp=m._ecp,
            basis={"Ce": m._basis["Ce"], "ghost-O": m._basis["O"]},
            verbose=0,
            max_memory=12000,
        )
    )
    ghost.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "ghost-O": aux}
    ghost.with_df.auxmol = df.addons.make_auxmol(ghost.mol, ghost.with_df.auxbasis)
    ce_tile_ghost._same_functions(m, ghost.mol)
    frame = ce_ground._basis(m)
    if isinstance(op, Future) and nuc != 0:
        raise ValueError("a deferred exterior must supply its own nuclear energy")

    def bath():
        ions = ce_ground._ions(shape[5][8:], shape[4][8:], False)
        full = ce_compensation._bath(m.copy(), ions, shape, 0.75)
        return (*ce_quickfield.reduced(shape, full), full)

    def atom():
        gas = ce_ground._reference(ce_environment.molecule(None))
        gas.kernel()
        ga = ce_joint._audit(gas, ce_oxygen.AUX)
        if ghost.mol.nelectron != 26 or ghost.mol._ecp != gas.mol._ecp:
            raise ValueError("different Ce core")
        return gas, ga, ce_environment._ionic_guess(gas, m, basis)

    other = pool.submit(ce_ground._hamiltonian, m.copy(), shape, frame)
    factors = pool.submit(host.with_df.build)
    dipoles = pool.submit(bath)
    gas, ga, seed = pool.submit(atom).result()
    pending = pool.submit(ghost.get_hcore)
    factors.result()
    ce_tile_ghost._same_functions(host.with_df.auxmol, ghost.with_df.auxmol)
    if not isinstance(host.with_df._cderi, np.ndarray):
        raise MemoryError("expected resident DF")
    host.with_df._cderi.flags.writeable = False
    ghost.with_df._cderi = host.with_df._cderi
    t1 = perf_counter()
    # The ghost core and the two-electron factor rotations are independent.
    factors = ce_field_fast.Factors(host, frame, pool)
    t2 = perf_counter()
    g, gr = solve_ghost(ghost, ce_oxygen._bare(gas, ghost), factors, pending)
    h, e = other.result()
    lift, env, full = dipoles.result()
    ready = perf_counter()
    if isinstance(op, Future):
        op, nuc = op.result()
    wait = perf_counter() - ready
    v = ce_field_fast._potential(frame[0], frame[2], op)
    if not np.isfinite(nuc):
        raise ValueError("invalid nuclear energy")
    env.h = h + v
    env.nuc = e + nuc
    ref, hr = ce_quickfield.close(host, seed, factors, env)
    hr.update(ce_quickfield.verify(env, lift, full, ref))
    return (
        gas,
        ref,
        g,
        dict(
            gas=ga,
            host=hr,
            ghost=gr,
            frame=factors.report,
            workspace_bytes=size,
            wait_field_s=wait,
            workers=workers,
            through_preparation_s=t1 - t0,
            transform_s=t2 - t1,
            wall_s=perf_counter() - t0,
        ),
    )


def solve(basis, aux, *, shape, extra=None, extra_nuclear=0.0, workers=3):
    """Accept a bare AO field or a Future of (field, nuclear increment in Ha).

    A deferred field must come from a separate executor. Only the host
    depends on this field. The ghost and all transforms are shared.
    """
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("one to three workers required")
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(workers) as pool,
    ):
        return _solve(shape, basis, aux, extra, extra_nuclear, workers, pool)
