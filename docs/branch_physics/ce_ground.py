"""Single-basis, shared scalar/spinor preparation of the B-direction host.

The packed D2 response is built before SCF in a complete S-orthonormal AO
frame. Only the scalar sector enters closed-shell SCF. Transport the actual
converged projector and Kramers pairs into this same frame for attachment.
"""

from __future__ import annotations

from copy import copy, deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.linalg import block_diag, cholesky, solve_triangular
from scipy.linalg.blas import dspmv
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from atomx.properties.transitions.la_radial import Ewald, ewald
from docs.branch_physics import (
    ce_angles,
    ce_batch,
    ce_bath,
    ce_compensation,
    ce_host,
    ce_joint,
    ce_modes,
    ce_project,
    ce_relax,
    ce_response,
)
from docs.branch_physics import ce_environment as env

_AUX = "def2-universal-jkfit"
_BASIS = "def2-svp"


def _orbits(x, *quantities, invert=False):
    """Represent each complete D2 orbit once, with its multiplicity."""
    tree = cKDTree(x)
    members = [np.arange(len(x))]
    for axis in ce_modes._AXES:
        dist, p = tree.query(x @ (2 * np.outer(axis, axis) - np.eye(3)))
        if (
            dist.max() > 1e-10
            or len(np.unique(p)) != len(x)
            or any(not np.allclose(q[p], q, atol=1e-12, rtol=0) for q in quantities)
        ):
            raise ValueError("incomplete D2 orbit or inconsistent source")
        members.append(p)
    if invert:
        # Reciprocal inputs explicitly contain both G and -G. A complex
        # conjugation paired with G -> -G leaves the real AO integral unchanged.
        dist, p = tree.query(-x)
        if dist.max() > 1e-10 or not np.allclose(
            quantities[0].conj(), quantities[0][p], atol=1e-12, rtol=0
        ):
            raise ValueError("unpaired reciprocal vectors")
        members.extend([p[r] for r in members])
    return np.unique(np.min(members, axis=0), return_counts=True)


def _representative(field):
    real, m = _orbits(field.points, field.charges, field.omit)
    g = np.vstack([field.reciprocal, -field.reciprocal])
    z = np.r_[field.coefficients, field.coefficients.conj()]
    rec, n = _orbits(g, z, invert=True)
    return Ewald(
        field.points[real],
        m * field.charges[real],
        field.omit[real],
        g[rec],
        z[rec] * (n / 2),
        field.eta,
    )


def _ions(atoms, xyz, reduced):
    from pyscf import gto

    rows = []
    potentials = {}
    if reduced:
        pick, mult = _orbits(xyz, np.array([1 if a == "Al" else 2 for a in atoms]))
    else:
        pick, mult = np.arange(len(xyz)), np.ones(len(xyz), int)
    for k, w in zip(pick, mult, strict=True):
        a = atoms[k]
        key = f"{a}{w}"
        rows.append((key, xyz[k]))
        if key not in potentials:
            ecp = deepcopy(gto.basis.load_ecp(ce_host.CORES[a], a))
            # Scale only radial coefficients of the linear ECP operator.
            # Core electron counts and the 14 physical monopoles are unchanged.
            for _, powers in ecp[1]:
                for terms in powers:
                    for row in terms:
                        row[1:] = [float(w * c) for c in row[1:]]
            potentials[key] = ecp
    ions = gto.M(
        atom=rows,
        unit="Bohr",
        verbose=0,
        basis={a: [[0, [1.0, 1.0]]] for a in ce_host.CORES},
        ecp=potentials,
        charge=3 * len(rows),
    )
    if not np.all(ions.atom_charges() == 3):
        raise ValueError("core charge mismatch")
    return ions


def _basis(mol):
    from pyscf import symm

    basis, labels = symm.basis.symm_adapted_basis(mol, "D2", coordinates=ce_modes._AXES)
    s = mol.intor_symmetric("int1e_ovlp")
    blocks = []
    for a in basis:
        l = cholesky(a.T @ s @ a, lower=True)
        blocks.append(solve_triangular(l, a.T, lower=True).T)
    c = np.column_stack(blocks)
    if np.linalg.norm(c.T @ s @ c - np.eye(mol.nao)) > 1e-9:
        raise ArithmeticError("incomplete D2 metric")
    return c, s @ c, np.repeat(labels, [x.shape[1] for x in basis])


def _hamiltonian(mol, shape, frame):
    cell, sites, q, old, new, atoms = shape
    if not np.allclose(
        mol.atom_coords(), env._oxygen_sites(new[:8]), atol=1e-10, rtol=0
    ):
        raise ValueError("wrong oxygen cage")
    field = ewald([cell] * 3, sites, q, env._oxygen_sites(old[:8]), *env._EWALD)
    xyz = mol.atom_coords()
    potential = field.at(xyz) + 3 * (
        1 / cdist(xyz, new[8:]) - 1 / cdist(xyz, old[8:])
    ).sum(axis=1)
    enuc = mol.energy_nuc() + mol.atom_charges() @ potential
    if frame is None:
        from pyscf.scf import hf

        boundary = ce_host.cation_field(mol, atoms[8:], old[8:], new[8:])
        return hf.get_hcore(mol) - (field.potential_matrix(mol) - boundary), float(enuc)
    c, sc, labels = frame
    selected = _representative(field)
    h = mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
    ions = _ions(atoms[8:], new[8:], True)
    h += (mol + ions).intor("ECPscalar", hermi=1, shls_slice=(0, mol.nbas, 0, mol.nbas))
    h -= selected.potential_matrix(mol)
    v = mol.intor("int1e_grids", hermi=1, grids=np.vstack([old[8:], new[8:]]))
    h += 3 * (v[:14] - v[14:]).sum(axis=0)
    # Reynolds symmetrization is block projection in the D2 basis.
    a = c.T @ h @ c
    a[labels[:, None] != labels] = 0.0
    h = sc @ a @ sc.T
    return (h + h.T) * 0.5, float(enuc)


@njit(cache=True)
def _packed_kernel(i, j, weight, sign, index, labels, grams):
    """Assemble the lower triangle directly in row order (BLAS upper AP).

    Both Gram matrices are symmetric. Selecting the (p,r) and (q,r)
    rows improves locality as s traverses adjacent orbital indices.
    """
    n = len(i)
    packed = np.empty(n * (n + 1) // 2)
    scale = weight / np.sqrt(2.0)
    for a in range(n):
        p, q = i[a], j[a]
        start = a * (a + 1) // 2
        for b in range(a + 1):
            r, s = i[b], j[b]
            g = labels[p] ^ labels[r]
            h = labels[p] ^ labels[s]
            v = (
                grams[g][index[p, r], index[q, s]]
                + sign * grams[h][index[q, r], index[p, s]]
            )
            value = -scale[a] * scale[b] * v
            if sign == 1:
                value += 2 * weight[a] * grams[0][a, b] * weight[b]
            packed[start + b] = value
    return packed


@njit(cache=True, fastmath={"contract", "reassoc"})
def _apply_three(packed, x):
    """Read each element once for three RHS. Permit FMA and reordered sums only."""
    y = np.empty_like(x)
    for a in range(x.shape[1]):
        start = a * (a + 1) // 2
        x0, x1, x2 = x[0, a], x[1, a], x[2, a]
        diag = packed[start + a]
        v0, v1, v2 = diag * x0, diag * x1, diag * x2
        # Every earlier column of y is initialized before its first update.
        for j in range(a):
            v = packed[start + j]
            v0 += v * x[0, j]
            v1 += v * x[1, j]
            v2 += v * x[2, j]
            y[0, j] += v * x0
            y[1, j] += v * x1
            y[2, j] += v * x2
        y[0, a], y[1, a], y[2, a] = v0, v1, v2
    return y.T


class _PackedMap:
    """One real symmetric exchange sector shared by scalar and spinor SCF."""

    def __init__(self, i, j, weight, sign, index, labels, grams):
        self.n = len(i)
        self.data = _packed_kernel(i, j, weight, sign, index, labels, grams)

    def __len__(self):
        return self.n

    def __matmul__(self, x):
        if x.ndim not in (1, 2) or x.shape[0] != self.n or x.dtype != np.float64:
            raise ValueError("incompatible packed response input")
        if x.ndim == 1:
            return dspmv(self.n, 1.0, self.data, x)
        if x.shape[1] == 3:
            return _apply_three(self.data, x.T.copy())
        # Independent convergence can leave a single state or a pair.
        return np.column_stack([self @ v for v in x.T])


class _Frame(ce_batch._Batch):
    """Use a fixed complete basis before, during and after SCF."""

    def __init__(self, mf, basis, bath):
        start = perf_counter()
        self.c, self.sc, self.labels = basis
        labels = self.labels
        self.nocc = mf.mol.nelectron // 2
        n = len(labels)
        x, y = np.tril_indices(n)
        g = labels[x] ^ labels[y]
        order = np.lexsort((y, x, labels[y], labels[x], g))
        i, j, g = x[order], y[order], g[order]
        self.i, self.j = i, j
        u = ce_batch._gauges()
        pair = u[labels[i]] @ u[labels[j]].conj().transpose(0, 2, 1)
        phase = np.einsum("pij,pij->p", pair, u[g].conj()).real * 0.5
        if not np.allclose(abs(phase), 1, atol=1.0e-12, rtol=0):
            raise ArithmeticError("invalid spin symmetry")
        self.weights = np.where(i == j, 1.0, np.sqrt(2.0)) * np.sign(phase)
        na = mf.with_df.get_naoaux()
        nf = len(bath)
        count = np.bincount(g, minlength=4)
        estimate = 8 * (
            2 * int(count @ count)
            + 3 * int(max(count)) ** 2
            + (4 * na + 4 * nf + 512) * n**2
            + 6 * na**2
        )
        if estimate > 5 * 1024**3:
            raise MemoryError("packed exchange workspace exceeds 5 GiB")
        frame = SimpleNamespace(
            df=ce_relax._transform(mf.mol, mf.with_df.loop(blksize=32), self.c, na),
            bath=ce_relax._transform(
                mf.mol, (bath[k : k + 32] for k in range(0, nf, 32)), self.c, nf
            ),
        )
        self.groups, self.kernels, self.fields, self.report = ce_batch._kernels(
            frame, mf.with_df.auxmol, labels, (i, j, g), constructor=_PackedMap
        )
        self.report.update(
            workspace_bytes=estimate,
            kernel_bytes=sum(op.data.nbytes for op in self.kernels),
            build_s=perf_counter() - start,
        )
        self.off = labels[:, None] != labels

    def scalar(self, dm):
        """Spin-summed AO density to J-K/2 plus the dipole response."""
        d = 0.5 * self.sc.T @ dm @ self.sc
        if not np.linalg.norm(d[self.off]) < 1.0e-9:
            raise ValueError("RHF density breaks D2")
        sl = self.groups[0]
        i, j, w = self.i[sl], self.j[sl], self.weights[sl]
        x = w * d[i, j]
        y = self.kernels[0] @ x - 2 * (self.fields.T @ (self.fields @ x))
        t = np.zeros_like(d)
        t[i, j] = t[j, i] = y / w
        return self.sc @ t @ self.sc.T

    def bind(self, dm, fock):
        self.p0 = 0.5 * self.sc.T @ dm @ self.sc
        self.fock = self.c.T @ fock @ self.c
        err = np.linalg.norm(self.fock[self.off])
        if not (err < 1.0e-9 and np.linalg.norm(self.p0[self.off]) < 1.0e-9):
            raise ArithmeticError("symmetry broken at stationarity")
        self.report["fock_forbidden"] = float(err)
        self.p0[self.off] = self.fock[self.off] = 0


def _snapshot(mf, bath, dm, j, k, frame):
    """The same stationary AO audit also supplies both projection operators."""
    ao = mf.get_hcore() + j - 0.5 * k
    if frame is not None:
        frame.bind(dm, ao)
    # This fixed-size DF calculation uses in-core factors. Keep their
    # identity across the projection and independent attachment solves.
    factors = mf.with_df._cderi
    if not isinstance(factors, np.ndarray):
        raise ValueError("in-core DF factors required")
    factors.flags.writeable = False
    mf.ce_ground = SimpleNamespace(
        ao_fock=ao,
        jk=(j, k),
        core=mf.get_hcore().copy(),
        coeff=mf.mo_coeff.copy(),
        energies=mf.mo_energy.copy(),
        bath=bath,
        df=mf.with_df,
        factors=factors,
        dm=dm.copy(),
        frame=frame,
    )


def _reference(mol):
    from pyscf import scf

    class AffineDIIS(scf.diis.CDIIS):
        """Use residuals directly, not a near-singular augmented Gram matrix."""

        def extrapolate(self, nd=None):
            n = self.get_num_vec() if nd is None else nd
            if n == 1:
                return self.get_vec(0).copy()
            errors = np.column_stack([self.get_err_vec(i) for i in range(n)])
            # c_last = 1 - sum(c[:-1]) enforces the affine constraint.
            last = errors[:, -1]
            c = np.linalg.lstsq(errors[:, :-1] - last[:, None], -last, rcond=None)[0]
            return sum(w * self.get_vec(i) for i, w in enumerate(np.r_[c, 1 - c.sum()]))

    mf = scf.RHF(mol).density_fit(auxbasis=_AUX)
    mf.DIIS = AffineDIIS
    mf.chkfile = None
    mf.conv_tol = 1.0e-11
    mf.conv_tol_grad = 1.0e-10
    return mf


def _view(mf):
    """Private read-only view of the two audited AO operators for projection."""
    frame = mf.ce_ground
    if (
        mf.with_df is not frame.df
        or mf.with_df._cderi is not frame.factors
        or mf.with_df.auxbasis != _AUX
        or frame.factors.flags.writeable
        or frame.bath.flags.writeable
        or not mf.ce_fixed_bath
        or mf.ce_bath_radius != 0.75
        or not np.array_equal(mf.mo_energy, frame.energies)
        or not np.array_equal(mf.get_hcore(), frame.core)
        or not np.array_equal(mf.mo_coeff, frame.coeff)
        or not np.array_equal(mf.make_rdm1(), frame.dm)
        or not np.array_equal(mf.mol.atom_coords(), mf.ce_bath_coords)
    ):
        raise ValueError("changed stationary reference")
    view = mf.copy()
    view.get_fock = lambda: frame.ao_fock

    def jk(*, dm):
        if not np.array_equal(dm, frame.dm):
            raise ValueError("density changed")
        return frame.jk

    view.get_jk = jk
    return view


def solve(*, reference=False, oxygen_basis=_BASIS, frame_type=_Frame):
    """Return gas, cluster, whitened bath and audit for the B_dir JKfit host.

    reference=True uses full real/reciprocal/ECP sums and the native AO
    DF-RHF feedback. Both routes start from the same ionic guess and solve
    directly with the final fitting basis and stationary induced dipoles.
    The default remains SVP. Larger oxygen bases can supply a bounded
    exchange representation with the same scalar and attachment maps.
    """
    from pyscf import lib

    t = perf_counter()
    shape = ce_angles.geometry("B_dir")
    _, _, _, _, new, atoms = shape
    gas = _reference(env.molecule(None))
    gas.kernel()
    report = dict(gas=ce_joint._audit(gas, _AUX))
    mol = env.molecule(new[:8], oxygen_basis=oxygen_basis)
    guess = env._ionic_guess(gas, mol, oxygen_basis)
    mf = _reference(mol)
    basis = None if reference else _basis(mol)
    t1 = perf_counter()
    h, enuc = _hamiltonian(mol, shape, basis)
    t2 = perf_counter()
    ions = _ions(atoms[8:], new[8:], False)
    a, const, field, u, bath = ce_compensation._bath(mol, ions, shape, 0.75)
    bath.flags.writeable = False
    t3 = perf_counter()
    mf.with_df.build()
    frame = None if reference else frame_type(mf, basis, bath)
    t4 = perf_counter()
    h0 = h - lib.unpack_tril(bath.T @ u)
    mf.get_hcore = lambda *args: h0
    mf.energy_nuc = lambda: enuc - 0.5 * (u @ u)
    bare = mf.get_veff

    def response(dm):
        if reference:
            return bare(mol, dm) - lib.unpack_tril(bath.T @ (bath @ ce_bath._pair(dm)))
        return frame.scalar(dm)

    mf.get_veff = lambda mol, dm, *args, **kwargs: response(dm)
    mf.kernel(dm0=guess)
    del mf.get_veff
    if not mf.converged:
        raise RuntimeError("joint D2 SCF did not converge")
    t5 = perf_counter()
    dm = mf.make_rdm1()
    packed = ce_bath._pair(dm)
    source = u + bath @ packed
    mu = solve_triangular(cholesky(a, lower=True).T, source)
    residual = np.linalg.norm(a @ mu - (const + field @ packed))
    stationary = h - lib.unpack_tril(bath.T @ source)
    mf.get_hcore = lambda *args: stationary
    mf.energy_nuc = lambda: enuc + 0.5 * (source @ source) - source @ u
    mf.ce_fixed_bath = True
    mf.ce_bath_radius = 0.75
    mf.ce_bath_coords = mol.atom_coords().copy()
    j, k = mf.get_jk(dm=dm)
    err = abs(mf.energy_tot(dm=dm, h1e=stationary, vhf=j - 0.5 * k) - mf.e_tot)
    effective = (
        (j - 0.5 * k - lib.unpack_tril(bath.T @ (bath @ packed)))
        if reference
        else frame.scalar(dm)
    )
    fock_err = np.linalg.norm(h0 + effective - (stationary + j - 0.5 * k))
    if not (err < 1.0e-8 and residual < 1.0e-10 and fock_err < 1.0e-8):
        raise ArithmeticError(f"stationary AO check failed {err} {residual} {fock_err}")
    _snapshot(mf, bath, dm, j, k, frame)
    report["cluster"] = ce_joint._audit(_view(mf), _AUX)
    if (
        max(report[region]["gradient_Ha"] for region in ("gas", "cluster"))
        >= mf.conv_tol_grad
    ):
        raise ArithmeticError("AO gradient exceeds requested SCF tolerance")
    report["polarization"] = dict(
        radius_cell=0.75,
        oxygen_count=len(u) // 3,
        alpha_bohr3=1 / a[0, 0],
        max_dipole_au=float(np.linalg.norm(mu.reshape(-1, 3), axis=1).max()),
        cycles=mf.cycles,
        energy_Ha=mf.e_tot,
        polarization_Ha=-0.5 * float(source @ source),
        gradient_Ha=report["cluster"]["gradient_Ha"],
        dipole_residual=float(residual),
        energy_check_Ha=float(err),
        fock_check_Ha=float(fock_err),
        mulliken_charges=mf.mulliken_pop(verbose=0)[1].tolist(),
    )
    report["wall_s"] = dict(
        initial=t1 - t,
        core=t2 - t1,
        field=t3 - t2,
        exchange=t4 - t3,
        scf=t5 - t4,
        audit=perf_counter() - t5,
        total=perf_counter() - t,
    )
    return gas, mf, bath, report


def project(gas, cluster):
    """Matched scalar projection and canonical virtual-space dressing."""
    view = _view(cluster)
    cg, cc, parts, projection = ce_project.project(gas, view)
    active, dress = ce_host.dress(view, cc)
    f = view.get_fock()
    field = sum(parts.values()) + (active.T @ f @ active - cc.T @ f @ cc)
    return cg, active, field, projection, dress


def shifts(gas, cluster, cg, active, orbs, bsp, h, *, bath):
    """Same constrained Kramers shifts as ce_batch with the existing cluster map."""
    start = perf_counter()
    if any(v.ndim != 2 or v.shape[1] != 12 for v in (cg, active)):
        raise ValueError("expected matched 4f and 5d frames")
    _view(cluster)
    fc = copy(cluster.ce_ground.frame)
    if fc is None:
        raise ValueError(
            "use ce_relax or ce_batch for a reference without a shared map"
        )
    if bath is not cluster.ce_ground.bath:
        raise ValueError("different stationary bath")
    fc.report = fc.report.copy()
    ce_response._spaces(cluster, active)
    a = fc.sc.T @ active
    if not np.linalg.norm(fc.p0 @ a) < 1.0e-9:
        raise ValueError("occupied attachment")
    fc.active = block_diag(a, a)
    pairs = ce_relax._pairs(orbs, bsp, np.asarray(h))
    fg = ce_batch._Batch(gas, cg, None)
    values = []
    report = {"batch": {}}
    # In the noncanonical AO frame exclusion uses the actual projector above.
    for name, frame, count in [("gas", fg, fg.nocc), ("cluster", fc, 0)]:
        vectors = np.array(
            [ce_batch._vector(frame.active @ p, frame.labels, count) for p in pairs]
        )
        results = ce_batch._solve(frame, vectors)
        report[name] = results
        report["batch"][name] = frame.report
        values.append(np.array([r["relaxation_Ha"] for r in results]))
    report["wall_s"] = perf_counter() - start
    return values[1] - values[0], report
