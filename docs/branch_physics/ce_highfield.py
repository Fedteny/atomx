"""D2 closed-shell exchange without the fourth-power orbital-pair map.

Factor each *current* scalar occupied projector in the full orthonormal
orbital frame. Only Coulomb factors transfer to a matched ghost problem.
All stationary states are checked with a separate AO J,K contraction.
"""

from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from docs.branch_physics import (
    ce_angles,
    ce_bath,
    ce_compensation,
    ce_environment,
    ce_ground,
    ce_joint,
    ce_oxygen,
    ce_tile,
    ce_tile_ghost,
)


def budget(n, m, nf):
    pair = n * (n + 1) // 2
    # Packed AO input, full pair transform, one rotated block and accumulating
    # factors, two packed fields, BLAS panels, plus room for AO work arrays.
    size = 8 * ((3 * m + 2 * nf) * pair + 600 * n * n + 8 * m * m)
    if size > 18 * 1024**3 or n > 800 or m > 1610:
        raise MemoryError("Ce oxygen frame exceeds the scalar benchmark allocation")
    return size


class Factors:
    def __init__(self, mf, basis):
        c, self.sc, labels = basis
        if not (
            np.array_equal(np.unique(labels), np.arange(4))
            and np.all(np.diff(labels) >= 0)
        ):
            raise ValueError("require four ordered D2 irreps")
        n = len(c)
        i, j = np.tril_indices(n)
        g = labels[i] ^ labels[j]
        order = np.argsort(g, kind="stable")
        i, j, g = i[order], j[order], g[order]
        groups = [slice(g.searchsorted(k), g.searchsorted(k + 1)) for k in range(4)]
        packed, _, self.report = ce_tile._operators(mf, c, (), i, j, groups)
        self.parts = [
            slice(labels.searchsorted(k), labels.searchsorted(k + 1)) for k in range(4)
        ]
        self.off = labels[:, None] != labels
        index = np.empty((n, n), dtype=np.int32)
        for sl in groups:
            x, y = i[sl], j[sl]
            index[x, y] = index[y, x] = np.arange(len(x))
        self.blocks = {}
        for k in range(4):
            z = packed[k]
            for a, ia in enumerate(self.parts):
                ib = self.parts[a ^ k]
                self.blocks[a, a ^ k] = np.ascontiguousarray(z[:, index[ia, ib]])
            packed[k] = None
        self.report["factor_bytes"] = sum(v.nbytes for v in self.blocks.values())

    def scalar(self, dm, ne):
        d = 0.5 * (self.sc.T @ dm @ self.sc)
        if not np.linalg.norm(d[self.off]) < 1e-9:
            raise ValueError("trial density breaks D2")
        occupied = []
        rho = 0
        for a, sl in enumerate(self.parts):
            p = d[sl, sl]
            ev, u = np.linalg.eigh(p)
            if not np.max(np.abs(ev - (ev > 0.5))) < 1e-9:
                raise ValueError("require idempotent occupied projector")
            occupied.append(np.ascontiguousarray(u[:, ev > 0.5]))
            z = self.blocks[a, a]
            rho = rho + z.reshape(len(z), -1) @ p.ravel()
        if 2 * sum(x.shape[1] for x in occupied) != ne:
            raise ValueError("changed electron count")
        out = np.zeros_like(d)
        for a, sl in enumerate(self.parts):
            z = self.blocks[a, a]
            val = (2 * rho @ z.reshape(len(z), -1)).reshape(z.shape[1:])
            for b, occ in enumerate(occupied):
                if not occ.shape[1]:
                    continue
                v = self.blocks[a, b]
                t = v.reshape(-1, len(occ)) @ occ
                y = t.reshape(*v.shape[:2], -1).transpose(1, 0, 2).reshape(len(val), -1)
                val -= y @ y.T
            out[sl, sl] = val
        result = self.sc @ out @ self.sc.T
        return 0.5 * (result + result.T)


def _view(mf, dm, j, k):
    core = mf.get_hcore().copy()
    ref = mf.copy()
    fock = core + j - 0.5 * k

    def check():
        if not np.array_equal(ref.make_rdm1(), dm) or not np.array_equal(
            core, ref.get_hcore()
        ):
            raise ValueError("stationary scalar state changed")

    def jk(*, dm):
        check()
        if not np.array_equal(ref.make_rdm1(), dm):
            raise ValueError("different scalar density")
        return j, k

    def f():
        check()
        return fock

    ref.get_jk = jk
    ref.get_fock = f
    return ref


def _scf(mf, seed, frame, *, env=None):
    from pyscf import lib

    start = perf_counter()

    def potential(mol, dm, *args, **kwargs):
        v = frame.scalar(dm, mol.nelectron)
        if env is not None:
            v -= lib.unpack_tril(env.bath.T @ (env.bath @ ce_bath._pair(dm)))
        return v

    if env is not None:
        h0 = env.h - lib.unpack_tril(env.bath.T @ env.u)
        mf.get_hcore = lambda *args: h0
        mf.energy_nuc = lambda: env.nuc - 0.5 * (env.u @ env.u)
    mf.get_veff = potential
    mf.kernel(dm0=seed)
    del mf.get_veff
    if not mf.converged:
        raise ArithmeticError("scalar D2 SCF did not converge")
    dm = mf.make_rdm1()
    report = dict(scf_s=perf_counter() - start)
    if env is not None:
        packed = ce_bath._pair(dm)
        source = env.u + env.bath @ packed
        mu = solve_triangular(cholesky(env.a, lower=True).T, source)
        res = np.linalg.norm(env.a @ mu - (env.const + env.field @ packed))
        if not res < 1e-10:
            raise ArithmeticError("dipole residual")
        h = env.h - lib.unpack_tril(env.bath.T @ source)
        mf.get_hcore = lambda *args: h
        mf.energy_nuc = lambda: env.nuc + 0.5 * (source @ source) - source @ env.u
        mf.ce_fixed_bath = True
        mf.ce_bath_radius = 0.75
        mf.ce_bath_coords = mf.mol.atom_coords().copy()
        report.update(
            dipole_residual=float(res),
            oxygen_count=len(mu) // 3,
            polarization_Ha=-0.5 * float(source @ source),
        )
    j, k = mf.get_jk(dm=dm)
    v = j - 0.5 * k
    err = np.linalg.norm(v - frame.scalar(dm, mf.mol.nelectron))
    energy = abs(mf.energy_tot(dm=dm, h1e=mf.get_hcore(), vhf=v) - mf.e_tot)
    if not (err < 1e-8 and energy < 1e-8):
        raise ArithmeticError(f"failed full AO audit {err}, {energy}")
    ref = _view(mf, dm, j, k)
    report.update(ce_joint._audit(ref, mf.with_df.auxbasis))
    if not report["gradient_Ha"] < mf.conv_tol_grad:
        raise ArithmeticError(f"scalar gradient {report['gradient_Ha']}")
    report.update(
        fock_error_Ha=float(err),
        energy_error_Ha=float(energy),
        total_s=perf_counter() - start,
    )
    return ref, report


def solve(basis, aux):
    """Fixed EXAFS geometry and bath, same orbital and JKfit shells on the ghosts."""
    from pyscf import df, gto

    start = perf_counter()
    shape = ce_angles.geometry("B_dir")
    xyz = shape[4]
    mol = ce_environment.molecule(xyz[:8], oxygen_basis=basis)
    mol.max_memory = 12000
    gas = ce_ground._reference(ce_environment.molecule(None))
    gas.kernel()
    ga = ce_joint._audit(gas, ce_oxygen.AUX)
    host = ce_ground._reference(mol)
    guest = aux
    if aux != ce_oxygen.AUX:
        host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O": aux}
        guest = {"Ce": ce_oxygen.AUX, "ghost-O": aux}
    m = df.addons.make_auxmol(mol, host.with_df.auxbasis).nao
    size = budget(mol.nao, m, 480)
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
    if trial.mol.nelectron != 26 or trial.mol._ecp != gas.mol._ecp:
        raise ValueError("different Ce core")
    seed = ce_environment._ionic_guess(gas, mol, basis)
    frame = ce_ground._basis(mol)
    h, enuc = ce_ground._hamiltonian(mol, shape, frame)
    t1 = perf_counter()
    print("core", mol.nao, m, t1 - start, flush=True)
    ions = ce_ground._ions(shape[5][8:], xyz[8:], False)
    a, const, field, u, bath = ce_compensation._bath(mol, ions, shape, 0.75)
    if len(bath) != 480:
        raise ValueError("unexpected bath")
    env = SimpleNamespace(h=h, nuc=enuc, a=a, const=const, field=field, u=u, bath=bath)
    t2 = perf_counter()
    host.with_df.build()
    ce_tile_ghost._same_functions(host.with_df.auxmol, trial.with_df.auxmol)
    if not isinstance(host.with_df._cderi, np.ndarray):
        raise MemoryError("expected resident factors")
    host.with_df._cderi.flags.writeable = False
    trial.with_df._cderi = host.with_df._cderi
    t3 = perf_counter()
    op = Factors(host, frame)
    t4 = perf_counter()
    print("operators", t4 - t3, t4 - start, flush=True)
    host, hr = _scf(host, seed, op, env=env)
    ghost, gr = _scf(trial, ce_oxygen._bare(gas, trial), op)
    return (
        gas,
        host,
        ghost,
        dict(
            gas=ga,
            host=hr,
            ghost=gr,
            frame=op.report,
            workspace_bytes=size,
            core_s=t1 - start,
            bath_s=t2 - t1,
            df_s=t3 - t2,
            transform_s=t4 - t3,
            wall_s=perf_counter() - start,
        ),
    )
