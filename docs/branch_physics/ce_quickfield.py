"""Single-field D2 calculation with reduced reaction-field SCF and full AO audits.

The real-space induced vector on each orbit transforms with the site.
Compression therefore acts on the *source and Hessian* before whitening.
The nonlinear problem remains in the same full D2 orbital frame.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from docs.branch_physics import (
    ce_bath,
    ce_compensation,
    ce_environment,
    ce_field_fast,
    ce_ground,
    ce_highfield,
    ce_joint,
    ce_modes,
    ce_oxygen,
    ce_tile_ghost,
)


def invariant(points):
    """Isometry from the invariant bath coordinates to all site vectors."""
    ids, counts = ce_ground._orbits(points)
    tree = cKDTree(points)
    rotations = [np.eye(3)] + [2 * np.outer(x, x) - np.eye(3) for x in ce_modes._AXES]
    out = []
    for i, n in zip(ids, counts, strict=True):
        # The sum over the stabilizer also handles an ion on a twofold axis.
        t = np.zeros((len(points), 3, 3))
        for r in rotations:
            d, j = tree.query(r @ points[i])
            if d > 1e-10:
                raise ValueError("incomplete orbit")
            t[j] += r
        t = t.reshape(-1, 3) * np.sqrt(n) / 4
        w, v = np.linalg.eigh(t.T @ t)
        if not np.allclose(w, w > 0.5, rtol=0, atol=1e-11):
            raise ArithmeticError("failed stabilizer average")
        out.append(t @ v[:, w > 0.5])
    u = np.column_stack(out)
    if not np.linalg.norm(u.T @ u - np.eye(u.shape[1])) < 1e-10:
        raise ArithmeticError("nonisometric vector frame")
    return u


def reduced(shape, data):
    """Project only the exactly invariant source. Return its full lift too."""
    a, const, field, _, _ = data
    points = ce_bath._centers(*shape[:3], shape[3][:8], 0.75)
    u = invariant(points)
    small = u.T @ a @ u
    s = u.T @ const
    if not (
        np.linalg.norm(a @ u - u @ small) < 1e-10
        and np.linalg.norm(const - u @ s) < 1e-10
    ):
        raise ValueError("external source or polarization breaks D2")
    f = csr_matrix(u.T) @ field
    l = cholesky(small, lower=True)
    return u, SimpleNamespace(
        a=small,
        const=s,
        field=f,
        u=solve_triangular(l, s, lower=True),
        bath=solve_triangular(l, f, lower=True),
    )


def verify(env, lift, full, host):
    """Require stationarity of all Cartesian components in the original metric."""
    from pyscf import lib

    p = ce_bath._pair(host.make_rdm1())
    a, const, field, u, white = full
    induced = lift @ np.linalg.solve(env.a, env.const + env.field @ p)
    source = const + field @ p
    res = np.linalg.norm(a @ induced - source)
    h = env.h - lib.unpack_tril(white.T @ (u + white @ p))
    dh = np.linalg.norm(h - host.get_hcore())
    if not (res < 1e-10 and dh < 1e-9):
        raise ArithmeticError(f"failed full reaction field {res}, {dh}")
    return dict(
        dipole_residual=float(res),
        full_hcore_residual=float(dh),
        oxygen_count=len(induced) // 3,
        invariant_dimension=env.a.shape[0],
    )


def audit_jk(df, dm, c, pool):
    """Use the untouched real packed AO factors for an independent audit."""
    from pyscf import lib

    if not (
        np.isrealobj(c)
        and np.isrealobj(df)
        and c.ndim == 2
        and df.ndim == 2
        and df.shape[1] == len(c) * (len(c) + 1) // 2
        and np.linalg.norm(2 * c @ c.T - dm) < 1e-10
    ):
        raise ValueError("unmatched closed-shell density or AO factors")
    p = ce_bath._pair(dm)
    n = len(c)

    def one(i):
        f = df[i : i + 16]
        j = (f @ p) @ f
        w = (lib.unpack_tril(f).reshape(-1, n) @ c).reshape(-1, n, c.shape[1])
        y = w.transpose(1, 0, 2).reshape(n, -1)
        return j, 2 * (y @ y.T)

    j = np.zeros_like(p)
    k = np.zeros_like(dm)
    for a, b in pool.map(one, range(0, len(df), 16)):
        j += a
        k += b
    return lib.unpack_tril(j), k


def close(mf, seed, op, env=None):
    # _closed supplies a custom J-K on each SCF step. Its final get_jk is
    # the separate full AO audit, whose two components projection reuses.
    calls = []

    def final(*, dm):
        c = mf.mo_coeff[:, mf.mo_occ == 2]
        t = perf_counter()
        result = audit_jk(mf.with_df._cderi, dm, c, op.pool)
        calls.append(perf_counter() - t)
        return result

    mf.get_jk = final
    view, audit = ce_field_fast._closed(mf, seed, op, env)
    if len(calls) != 1:
        raise ArithmeticError("unexpected number of AO audits")
    audit["ao_audit_s"] = calls[0]
    return view, audit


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
        return (*reduced(shape, full), full)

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
    factors.result()
    ce_tile_ghost._same_functions(host.with_df.auxmol, ghost.with_df.auxmol)
    if not isinstance(host.with_df._cderi, np.ndarray):
        raise MemoryError("expected resident DF")
    host.with_df._cderi.flags.writeable = False
    ghost.with_df._cderi = host.with_df._cderi
    t1 = perf_counter()
    # Overlap the end of the core calculation with factor rotation.
    factors = ce_field_fast.Factors(host, frame, pool)
    t2 = perf_counter()
    g, gr = close(ghost, ce_oxygen._bare(gas, ghost), factors)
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
    ref, hr = close(host, seed, factors, env)
    hr.update(verify(env, lift, full, ref))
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
