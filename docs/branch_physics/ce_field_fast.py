"""D2 scalar CeO8 on the same AO and full JKfit spaces as ce_highfield.

First rotate the auxiliary leg into its exact symmetry sectors. Factor the
orbital transformation into sparse orthogonal combinations and dense
within-irrep metric factors. One occurrence of each distinct real symmetric
block supplies both exchange orientations. The full AO contraction is
never inferred from the reduced data in the final SCF audit.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import dtrmm
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from docs.branch_physics import (
    ce_angles,
    ce_batch,
    ce_compensation,
    ce_environment,
    ce_ground,
    ce_highfield,
    ce_joint,
    ce_modes,
    ce_oxygen,
    ce_tile_ghost,
)


@njit(nogil=True, cache=True)
def _sparse(data, ix, ptr, x):
    """Batch S.T @ x, no magnitude cutoff on S."""
    out = np.empty_like(x)
    for b in range(len(x)):
        for p in range(x.shape[1]):
            out[b, p, :] = 0.0
            for k in range(ptr[p], ptr[p + 1]):
                w = data[k]
                j = ix[k]
                for i in range(x.shape[2]):
                    out[b, p, i] += w * x[b, j, i]
    return out


def _triangular(x, left, right):
    """Apply the two lower inverse Cholesky factors to all packed slices."""
    m, n, k = x.shape
    u = dtrmm(1.0, right, x.reshape(m * n, k).T, lower=1)
    v = u.T.reshape(m, n, k).transpose(1, 0, 2).reshape(n, m * k)
    return dtrmm(1.0, left, v, lower=1).reshape(n, m, k)


def _decompose(mol, basis):
    from pyscf import symm

    c, _, labels = basis
    groups, irreps = symm.basis.symm_adapted_basis(
        mol, "D2", coordinates=ce_modes._AXES
    )
    if list(irreps) != list(range(4)) or not np.array_equal(
        labels, np.repeat(irreps, [x.shape[1] for x in groups])
    ):
        raise ValueError("ordered complete D2 frame required")
    q = np.column_stack(groups)
    if np.linalg.norm(q.T @ q - np.eye(len(c))) >= 1e-10:
        raise ValueError("nonorthogonal D2 basis")
    overlap = mol.intor_symmetric("int1e_ovlp")
    parts = []
    lifts = []
    start = 0
    for u in groups:
        sl = slice(start, start + u.shape[1])
        start = sl.stop
        l = cholesky(u.T @ overlap @ u, lower=True)
        w = solve_triangular(l, np.eye(len(l)), lower=True)
        if not np.linalg.norm(u @ w.T - c[:, sl]) < 1e-10:
            raise ValueError("incompatible D2 Cholesky gauge")
        lifts.append(w)
        parts.append(sl)
    return csr_matrix(q.T), lifts, parts


class Factors:
    def __init__(self, mf, basis, pool):
        from pyscf import lib

        start = perf_counter()
        c, self.sc, labels = basis
        self.c = c
        self.off = labels[:, None] != labels
        q, w, self.parts = _decompose(mf.mol, basis)
        t, g, error = ce_batch._rotation(mf.with_df.auxmol)
        inp = mf.with_df._cderi
        n = len(c)
        if (
            inp.shape != (len(t), n * (n + 1) // 2)
            or np.iscomplexobj(inp)
            or not np.array_equal(np.unique(g), np.arange(4))
            or np.any(np.diff(g) < 0)
        ):
            raise ValueError("require ordered complete real D2 auxiliary space")
        rotated = np.empty_like(inp)

        def rotate(i):
            # Contiguous output tiles avoid false sharing between workers.
            sl = slice(i, i + 8192)
            np.matmul(t, inp[:, sl], out=rotated[:, sl])

        list(pool.map(rotate, range(0, inp.shape[1], 8192)))
        split = perf_counter()
        sizes = np.bincount(g)
        counts = np.bincount(labels)
        self.blocks = {
            (a, b): np.empty((na, sizes[a ^ b], nb))
            for a, na in enumerate(counts)
            for b, nb in enumerate(counts)
        }
        lowers = [np.tril_indices(r) for r in counts]

        def process(task):
            offset, k, i = task
            sl = slice(i, min(i + 8, sizes[k]))
            full = lib.unpack_tril(rotated[offset + sl.start : offset + sl.stop])
            first = _sparse(q.data, q.indices, q.indptr, full)
            z = _sparse(
                q.data,
                q.indices,
                q.indptr,
                np.ascontiguousarray(first.transpose(0, 2, 1)),
            )
            leak = 0.0
            for a, ia in enumerate(self.parts):
                for b, ib in enumerate(self.parts[: a + 1]):
                    tmp = _triangular(z[:, ia, ib], w[a], w[b])
                    if a ^ b != k:
                        if a == b:
                            p, r = lowers[a]
                            tmp = tmp[p, :, r]
                        leak += (
                            np.einsum("ijk,ijk->", tmp, tmp)
                            if tmp.ndim == 3
                            else np.einsum("ij,ij->", tmp, tmp)
                        )
                        continue
                    self.blocks[a, b][:, sl, :] = tmp
                    if b != a:
                        self.blocks[b, a][:, sl, :] = tmp.transpose(2, 1, 0)
            return leak

        jobs = [
            (g.searchsorted(k), k, i)
            for k, nk in enumerate(sizes)
            for i in range(0, nk, 8)
        ]
        leak = float(np.sqrt(sum(pool.map(process, jobs))))
        if not leak < 1e-8:
            raise ArithmeticError(f"D2 leakage {leak}")
        self.report = dict(
            rotation_error=error,
            df_forbidden=leak,
            factor_bytes=sum(x.nbytes for x in self.blocks.values()),
            auxiliary_s=split - start,
            orbital_s=perf_counter() - split,
        )
        self.pool = pool

    def scalar(self, dm, ne):
        if not np.isrealobj(dm) or not np.allclose(dm, dm.T, atol=1e-10, rtol=0):
            raise ValueError("require real symmetric RHF density")
        d = 0.5 * (self.sc.T @ dm @ self.sc)
        if not np.linalg.norm(d[self.off]) < 1e-9:
            raise ValueError("trial density breaks D2")
        occ = []
        rho = 0
        for a, sl in enumerate(self.parts):
            p = d[sl, sl]
            e, v = np.linalg.eigh(p)
            if not np.max(abs(e - (e > 0.5))) < 1e-9:
                raise ValueError("non-idempotent density")
            occ.append(np.ascontiguousarray(v[:, e > 0.5]))
            rho = rho + np.einsum("ipj,ij->p", self.blocks[a, a], p)
        if 2 * sum(s.shape[1] for s in occ) != ne:
            raise ValueError("changed electron count")
        out = np.zeros_like(d)

        def sector(a):
            sl = self.parts[a]
            val = 2 * np.einsum("ipj,p->ij", self.blocks[a, a], rho)
            for b, o in enumerate(occ):
                if o.shape[1]:
                    v = self.blocks[a, b]
                    t = (v.reshape(-1, len(o)) @ o).reshape(len(val), -1)
                    val -= t @ t.T
            out[sl, sl] = val

        list(self.pool.map(sector, range(4)))
        v = self.sc @ out @ self.sc.T
        return 0.5 * (v + v.T)


def _potential(c, labels, extra):
    if extra is None:
        return 0.0
    v = np.asarray(extra)
    if (
        v.shape != c.shape
        or not np.isrealobj(v)
        or not np.isfinite(v).all()
        or not np.allclose(v, v.T, rtol=0, atol=1e-11)
    ):
        raise ValueError("invalid real symmetric AO potential")
    if not np.linalg.norm((c.T @ v @ c)[labels[:, None] != labels]) < 1e-9:
        raise ValueError("external potential breaks D2")
    return v


def _residual(f, d, parts):
    """Exact Frobenius coordinates of the real antisymmetric D2 commutator."""
    vectors = []
    for sl in parts:
        fd = f[sl, sl] @ d[sl, sl]
        vectors.append((fd - fd.T)[np.tril_indices(len(fd), -1)])
    return np.sqrt(2.0) * np.concatenate(vectors)


def _closed(mf, seed, op, env=None):
    """Same orthonormal affine DIIS, with redundant residual entries removed."""
    from pyscf import lib

    c = op.c

    def check(x):
        if x is None or x.shape != c.shape:
            raise ValueError("require the full orthonormal PySCF error metric")

    def block(h):
        f = c.T @ h @ c
        if not np.linalg.norm(f[op.off]) < 1e-9:
            raise ValueError("Fock operator breaks D2")
        return f

    def eig(h, s, overwrite=False, x=None):
        check(x)
        f = block(h)

        def one(sl):
            e, u = np.linalg.eigh(f[sl, sl])
            return e, c[:, sl] @ u

        ev, cols = zip(*op.pool.map(one, op.parts), strict=True)
        e = np.concatenate(ev)
        order = np.argsort(e, kind="stable")
        return e[order], np.column_stack(cols)[:, order]

    class Compact(mf.DIIS):
        def update(self, s, d, f, *args, **kwargs):
            check(self.Corth)
            if self.damp != 0 or self.rollback:
                raise ValueError("require undamped affine DIIS")
            p = op.sc.T @ d @ op.sc
            if not np.linalg.norm(p[op.off]) < 2e-9:
                raise ValueError("DIIS iterate breaks D2")
            err = _residual(block(f), p, op.parts)
            return lib.diis.DIIS.update(self, f, xerr=err)

    original = mf.DIIS
    mf.eig = eig
    mf.DIIS = Compact
    ref, report = ce_highfield._scf(mf, seed, op, env=env)
    del ref.eig
    ref.DIIS = original
    return ref, report


def _solve(basis, aux, shape, fields, pool, workers):
    from pyscf import df, gto

    start = perf_counter()
    xyz = shape[4]
    mol = ce_environment.molecule(xyz[:8], oxygen_basis=basis)
    mol.max_memory = 12000
    host = ce_ground._reference(mol)
    guest = aux
    if aux != ce_oxygen.AUX:
        host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O": aux}
        guest = {"Ce": ce_oxygen.AUX, "ghost-O": aux}
    m = df.addons.make_auxmol(mol, host.with_df.auxbasis).nao
    # An additional converged host retains C, h, F, J, K, D, the external
    # operator, and auxiliary AO snapshots. All share read-only DF factors.
    size = ce_highfield.budget(mol.nao, m, 480) + 12 * mol.nao**2 * 8 * (
        len(fields) - 1
    )
    if size > 18 * 1024**3:
        raise MemoryError("too many retained host solutions")
    trial = ce_ground._reference(
        gto.M(
            atom=[("Ce", mol.atom_coord(0))]
            + [("ghost-O", x) for x in mol.atom_coords()[1:]],
            unit="bohr",
            charge=4,
            ecp=mol._ecp,
            verbose=0,
            max_memory=mol.max_memory,
            basis={"Ce": mol._basis["Ce"], "ghost-O": mol._basis["O"]},
        )
    )
    trial.with_df.auxbasis = guest
    trial.with_df.auxmol = df.addons.make_auxmol(trial.mol, guest)
    ce_tile_ghost._same_functions(mol, trial.mol)
    frame = ce_ground._basis(mol)
    external = [
        (_potential(frame[0], frame[2], extra), float(e)) for extra, e in fields
    ]

    def fit():
        t = perf_counter()
        host.with_df.build()
        return perf_counter() - t

    def bath():
        t = perf_counter()
        ions = ce_ground._ions(shape[5][8:], xyz[8:], False)
        fields = ce_compensation._bath(mol.copy(), ions, shape, 0.75)
        return fields, perf_counter() - t

    def core():
        t = perf_counter()
        h, e = ce_ground._hamiltonian(mol.copy(), shape, frame)
        return h, e, perf_counter() - t

    gas = ce_ground._reference(ce_environment.molecule(None))
    gas.kernel()
    ga = ce_joint._audit(gas, ce_oxygen.AUX)
    if trial.mol.nelectron != 26 or trial.mol._ecp != gas.mol._ecp:
        raise ValueError("different Ce core")
    seed = ce_environment._ionic_guess(gas, mol, basis)
    jobs = [pool.submit(f) for f in (fit, core, bath)]
    df_s = jobs[0].result()
    h, enuc, core_s = jobs[1].result()
    (a, const, field, u, white), bath_s = jobs[2].result()
    if len(white) != 480:
        raise ValueError("unexpected bath")
    ce_tile_ghost._same_functions(host.with_df.auxmol, trial.with_df.auxmol)
    if not isinstance(host.with_df._cderi, np.ndarray):
        raise MemoryError("expected resident factors")
    host.with_df._cderi.flags.writeable = False
    trial.with_df._cderi = host.with_df._cderi
    t3 = perf_counter()
    op = Factors(host, frame, pool)
    t4 = perf_counter()
    ghost, gr = _closed(trial, ce_oxygen._bare(gas, trial), op)
    t5 = perf_counter()
    rows = []
    for i, (v, e) in enumerate(external):
        t = perf_counter()
        env = SimpleNamespace(
            h=h + v, nuc=enuc + e, a=a, const=const, field=field, u=u, bath=white
        )
        ref, hr = _closed(host.copy(), seed.copy(), op, env)
        now = perf_counter()
        rows.append(
            (
                gas,
                ref,
                ghost,
                dict(
                    gas=ga,
                    host=hr,
                    ghost=gr,
                    frame=op.report,
                    workspace_bytes=size,
                    workers=workers,
                    core_s=core_s,
                    bath_s=bath_s,
                    df_s=df_s,
                    through_preparation_s=t3 - start,
                    transform_s=t4 - t3,
                    through_ghost_s=t5 - start,
                    host_s=now - t,
                    field_index=i,
                    field_count=len(fields),
                    wall_s=now - start,
                ),
            )
        )
    return rows


def solve_fields(basis, aux, *, shape, fields, workers=1):
    """Independent host solutions from one ionic guess and one matched ghost.

    Each (extra, extra_nuclear) contains a real D2-symmetric AO one-electron
    operator and a host-only nuclear constant in Ha. None denotes a zero
    operator. Only the externally specified Hamiltonian may differ. Each
    entry's wall_s includes shared setup, ghost and all host solves so far.
    No values are cached between calls. Use one BLAS and OpenMP thread per
    worker, including in the calling process.
    """
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("require one to three workers")
    fields = tuple(fields)
    if not fields:
        raise ValueError("empty field sequence")
    if any(
        not isinstance(e, (int, float, np.integer, np.floating)) or not np.isfinite(e)
        for _, e in fields
    ):
        raise ValueError("invalid nuclear term")
    if shape is None:
        shape = ce_angles.geometry("B_dir")
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        return _solve(basis, aux, shape, fields, pool, workers)


def solve(basis, aux, *, extra=None, extra_nuclear=0.0, shape=None, workers=1):
    """Single-field interface. See solve_fields for operator and timing scope."""
    return solve_fields(
        basis, aux, shape=shape, fields=[(extra, extra_nuclear)], workers=workers
    )[0]
