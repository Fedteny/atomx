"""Coherent (110) YAG:Ce film limit and an unrelaxed EFG antisite control.

Run in four pinned cores with single-thread BLAS and the audited 132-spline
ion. No spectra enter cell, strain, defect or site weights. The local EXAFS
cage and the frozen O²⁻ centers follow the homogeneous lattice deformation.
The spherical ion shape stays fixed. Recompute the full occupied projector.
"""

from __future__ import annotations

import hashlib
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from atomx.properties.transitions import la_radial
from docs.branch_physics import (
    ce_aimp,
    ce_bath,
    ce_environment,
    ce_field_fast,
    ce_grid128,
    ce_ground,
    ce_highfield,
    ce_host,
    ce_interion,
    ce_ionpanel,
    ce_joint,
    ce_modes,
    ce_outer,
    ce_oxygen,
    ce_quickfield,
    ce_shells,
    ce_structure,
    ce_survey,
    ce_tile_ghost,
    ce_yag,
)

# Gorbenko et al. doi:10.3390/ma16051869, sample 1, substrate only.
SUBSTRATE_A = 11.9930
# Room temperature undoped YAG single crystal, doi:10.1063/5.0024723.
C_GPA = (332.43, 109.58, 114.81)
# The six unoriented cubic <110> normals modulo the Ce site's D2.
NORMALS = {"y": ((0, 1, 1), 1), "z": ((0, -1, 1), 1), "mixed": ((1, 1, 0), 4)}
CASES = ("y", "z", "mixed", "free", "antisite_a", "antisite_b", "radial")
BASIS = "aug-cc-pvtz"


def stress(e):
    """Cubic Hooke law in the crystal frame with tensor shear strain."""
    c11, c12, c44 = C_GPA
    return 2 * c44 * e + np.diag((c11 - c12 - 2 * c44) * np.diag(e) + c12 * np.trace(e))


def clamped(cell_A, normal):
    """In-plane coherent misfit, no traction along the film normal."""
    n = np.asarray(normal, float)
    if n.shape != (3,) or sorted(abs(n)) != [0, 1, 1] or not 0 < cell_A < np.inf:
        raise ValueError("expected cubic <110> and positive lattice constant")
    n = n / np.sqrt(2)
    p = np.outer(n, n)
    e = (SUBSTRATE_A / cell_A - 1) * (np.eye(3) - p)
    e -= p * (n @ stress(e) @ n) / (n @ stress(p) @ n)
    if not (np.linalg.norm(stress(e) @ n) < 1e-10 and np.linalg.norm(e) < 0.01):
        raise ArithmeticError("outside traction-free small-strain limit")
    return np.eye(3) + e


def lattice(shape, f):
    """Transform both direct and reciprocal spheres, with dual cutoffs."""
    cell, sites, q, old = shape[:4]
    eta, r, g = ce_environment._EWALD
    s = np.linalg.svd(f, compute_uv=False)
    if not (np.linalg.det(f) > 0 and np.max(abs(s - 1)) < 0.01):
        raise ValueError("invalid deformation")
    omit = np.vstack([np.zeros(3), old[:8]])
    base = la_radial.ewald(
        [cell] * 3, sites, q, omit, eta, r / s[-1] + 1e-9, g * s[0] + 1e-9
    )
    real = base.points @ f.T
    keep = np.linalg.norm(real, axis=1) <= r
    if not np.all(keep[base.omit]):
        raise ValueError("missing explicit ion")
    wave = base.reciprocal @ np.linalg.inv(f)
    wave = wave[np.linalg.norm(wave, axis=1) <= 2 * eta * g]
    k2 = np.sum(wave**2, axis=1)
    rho = np.exp(1j * wave @ (sites @ f.T).T) @ q
    coeff = (
        8 * np.pi / (cell**3 * np.linalg.det(f)) * np.exp(-k2 / (4 * eta**2)) / k2 * rho
    )
    return la_radial.Ewald(
        real[keep], base.charges[keep], base.omit[keep], wave, coeff, eta
    )


def cations(shape, swap):
    """Two distinct nearest Y–octahedral Al pair orbits in the 14 cores."""
    atoms = list(shape[5][8:])
    if swap is not None:
        # Central Ce at fractional (1/8,0,1/4). Fix the 16a site at the
        # origin. Its C1 stabilizer leaves two inequivalent 24c neighbors.
        if swap not in (10, 12):
            raise ValueError("unregistered Y–Al pair")
        xyz = shape[3][8:]
        ids = cdist(xyz, shape[1]).argmin(axis=1)
        if not (
            atoms[2] == "Al"
            and atoms[swap] == "Y"
            and ids[2] == 24
            and ids[swap] < 24
            and np.allclose(xyz[2] / shape[0], [-0.125, 0, -0.25])
            and np.isclose(
                np.linalg.norm(xyz[2] - xyz[swap]) / shape[0], np.sqrt(5) / 8
            )
        ):
            raise ValueError("changed YAG shell ordering")
        atoms[2], atoms[swap] = atoms[swap], atoms[2]
    return atoms


def geometry(key):
    if key not in CASES:
        raise ValueError("unknown strain case")
    swap = {"antisite_a": 10, "antisite_b": 12}.get(key)
    shape, meta = ce_outer.structure(
        "film" if key in NORMALS or key == "free" else "paterek"
    )
    if key == "radial":
        # doi:10.1039/C2JM34479C Table III, most stable defect 1a.
        # Transfer only its shell averages, neither a measured cage nor
        # a reconstruction of orientations, remote antisite or other shells.
        r = np.array([[2.427, 2.420, 2.405, 2.414], [2.516, 2.518, 2.516, 2.450]])
        new = shape[4].copy()
        lengths = np.linalg.norm(new[:8], axis=1) * ce_host.ANGSTROM
        if not np.allclose(lengths, np.repeat([2.4, 2.5], 4)):
            raise ValueError("changed radial ordering")
        new[:8] *= (np.repeat(r.mean(axis=1), 4) / lengths)[:, None]
        shape = (*shape[:4], new, shape[5])
        meta["source"] = "1a shell-mean radii only, common angles and cations"
    return shape, meta, swap


def core(mol, shape, f, swap, d2):
    from pyscf.scf import hf

    old, new = [x[8:] @ f.T for x in shape[3:5]]
    field = lattice(shape, f)
    xyz = mol.atom_coords()
    # Reduce only the unperturbed periodic part, before adding the C1 defect.
    if d2:
        c, sc, labels = ce_ground._basis(mol)
        z = c.T @ ce_ground._representative(field).potential_matrix(mol) @ c
        z[labels[:, None] != labels] = 0
        v = sc @ z @ sc.T
    else:
        v = field.potential_matrix(mol)
    h = hf.get_hcore(mol) - 0.5 * (v + v.T)
    h += ce_host.cation_field(mol, cations(shape, swap), old, new)
    potential = field.at(xyz) + 3 * (1 / cdist(xyz, new) - 1 / cdist(xyz, old)).sum(
        axis=1
    )
    return h, float(mol.energy_nuc() + mol.atom_charges() @ potential)


def bath(mol, shape, f):
    """Advect the same bath sites, keep bulk electronic permittivity."""
    cell, sites, q, old, new, _ = shape
    points = ce_bath._centers(cell, sites, q, old[:8], 0.75) @ f.T
    eps = ce_yag.EPS_ELECTRONIC
    alpha = 3 * cell**3 * np.linalg.det(f) / (4 * np.pi * 96) * (eps - 1) / (eps + 2)
    a = ce_bath._dipoles(points, alpha)
    const = ce_bath._sources(points, mol.atom_coords(), mol.atom_charges())
    const += ce_bath._sources(points, new[8:] @ f.T, np.full(14, 3.0))
    const -= ce_bath._sources(
        points,
        np.vstack([np.zeros(3), old @ f.T]),
        np.repeat([3.0, -2.0, 3.0], [1, 8, 14]),
    )
    l = cholesky(a, lower=True)
    field = ce_bath._fields(mol, points)
    return SimpleNamespace(
        a=a,
        const=const,
        field=field,
        u=solve_triangular(l, const, lower=True),
        bath=solve_triangular(l, field, lower=True),
    )


def outer(m, shape, f, d2):
    from pyscf import gto

    t = perf_counter()
    basis, count = ce_ionpanel.PRIMARY
    points = ce_aimp.centers(shape, count) @ f.T
    o, p, b, _, info = ce_interion.exterior(shape, basis, points)
    v = gto.intor_cross("int1e_ovlp", m, o)
    mono = m.intor("int1e_grids", hermi=1, grids=points).sum(axis=0)
    nuclear = 10 * np.sum(1 / cdist(m.atom_coords(), points), axis=1)
    for i, x in enumerate(m.atom_coords()):
        with o.with_rinv_origin(x):
            nuclear[i] -= 2 * np.einsum("ij,ij", o.intor_symmetric("int1e_rinv"), p)
    enuc = float(m.atom_charges() @ nuclear)
    t0 = perf_counter()
    (j, k), jobs = ce_interion.direct(m, o, p, points, 4, reduce=d2)
    op = j - 10 * mono + k + v @ b @ v.T
    if not np.linalg.norm(op - op.T) < 1e-9:
        raise ArithmeticError("non-Hermitian exterior")
    info.update(
        chunks=jobs,
        direct_s=perf_counter() - t0,
        wall_s=perf_counter() - t,
        nuclear_Ha=enuc,
        total_operator_sha256=hashlib.sha256(op.tobytes()).hexdigest(),
    )
    return (op + op.T) * 0.5, enuc, info


class Full:
    """C1 closed shells. Retain every occupied direction, no symmetry filter."""

    def __init__(self, mf, pool):
        self.l = cholesky(mf.get_ovlp(), lower=True)
        self.pool = pool
        self.df = mf.with_df._cderi

    def scalar(self, dm, ne):
        w, u = np.linalg.eigh(0.5 * self.l.T @ dm @ self.l)
        occ = w > 0.5
        if 2 * sum(occ) != ne or not np.max(abs(w - occ)) < 1e-9:
            raise ValueError("expected idempotent closed shell")
        c = solve_triangular(self.l.T, u[:, occ])
        j, k = ce_quickfield.audit_jk(self.df, dm, c, self.pool)
        return j - 0.5 * k


def solve(shape, f, swap, pool):
    from pyscf import df, gto

    t = perf_counter()
    d2 = np.allclose(
        ce_modes._AXES @ f @ ce_modes._AXES.T,
        np.diag(np.diag(ce_modes._AXES @ f @ ce_modes._AXES.T)),
        atol=1e-12,
        rtol=0,
    )
    m = ce_environment.molecule(shape[4][:8] @ f.T, oxygen_basis=BASIS)
    m.max_memory = 12000
    host = ce_ground._reference(m)
    host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O": ce_outer.AUX}
    size = ce_highfield.budget(
        m.nao, df.addons.make_auxmol(m, host.with_df.auxbasis).nao, 480
    )
    if size > 18 * 1024**3:
        raise MemoryError("workspace exceeds 18 GiB")
    gas = ce_ground._reference(ce_environment.molecule(None))
    gas.kernel()
    guest = ce_ground._reference(
        gto.M(
            atom=[("Ce", m.atom_coord(0))]
            + [("ghost-O", x) for x in m.atom_coords()[1:]],
            unit="bohr",
            charge=4,
            ecp=m._ecp,
            verbose=0,
            max_memory=m.max_memory,
            basis={"Ce": m._basis["Ce"], "ghost-O": m._basis["O"]},
        )
    )
    guest.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "ghost-O": ce_outer.AUX}
    guest.with_df.auxmol = df.addons.make_auxmol(guest.mol, guest.with_df.auxbasis)
    ce_tile_ghost._same_functions(m, guest.mol)
    ga = ce_joint._audit(gas, ce_oxygen.AUX)
    seed = ce_environment._ionic_guess(gas, m, BASIS)
    v, e, audit = outer(m, shape, f, d2)
    print("outer", audit["wall_s"], flush=True)
    hjob = pool.submit(core, m.copy(), shape, f, swap, d2)
    bjob = pool.submit(bath, m.copy(), shape, f)
    host.with_df.build()
    h, enuc = hjob.result()
    env = bjob.result()
    env.h, env.nuc = h + v, enuc + e
    ce_tile_ghost._same_functions(host.with_df.auxmol, guest.with_df.auxmol)
    host.with_df._cderi.flags.writeable = False
    guest.with_df._cderi = host.with_df._cderi
    prep = perf_counter() - t
    print("prepared", prep, flush=True)
    if d2 and swap is None:
        op = ce_field_fast.Factors(host, ce_ground._basis(m), pool)
        close = ce_quickfield.close
    else:
        op = Full(host, pool)
        close = ce_highfield._scf
    ghost, gr = close(guest, ce_oxygen._bare(gas, guest), op)
    print("ghost", gr["total_s"], flush=True)
    ref, hr = close(host, seed, op, env=env)
    return (
        gas,
        ref,
        ghost,
        dict(
            gas=ga,
            host=hr,
            ghost=gr,
            d2=d2 and swap is None,
            exterior=audit,
            workspace_bytes=size,
            preparation_s=prep,
        ),
    )


def polarized(atom, m, row, c, n):
    mu = ce_survey._lift(c.T @ (-m.intor_symmetric("int1e_r", comp=3)) @ c)
    field = ce_survey._lift(row["matrix_Ha"])
    e = atom[2][[0, 6, 14, 18]]
    avg = ce_grid128._bands(e, field, mu)
    row["replay"] = ce_survey._delta(avg, row["bands"])
    if n is None:
        return
    along = np.einsum("ij,jkl->ikl", np.outer(n, n) / 2, mu)
    p = ce_grid128._bands(e, field, np.sqrt(3) * along)["oscillator_strength"]
    t = ce_grid128._bands(e, field, np.sqrt(1.5) * (mu - along))["oscillator_strength"]
    if not np.allclose(
        np.array(p) + 2 * np.array(t),
        3 * np.array(avg["oscillator_strength"]),
        rtol=0,
        atol=1e-12,
    ):
        raise ArithmeticError("polarization sum")
    row.update(normal_incidence=t, parallel_to_normal=p)


def identity():
    s = ce_ionpanel.identity()
    for k in (
        __file__,
        la_radial.__file__,
        ce_bath.__file__,
        ce_quickfield.__file__,
        ce_ionpanel.HERE / "ce_ionpanel.json",
    ):
        p = Path(k).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    s.update(
        baseline="72cb5c2b9801b204cbfbbddb356d4a8f1712460d",
        C_GPa=C_GPA,
        substrate_A=SUBSTRATE_A,
        film="10.3390/ma16051869, sample 1 (110)",
        elastic="10.1063/5.0024723",
        defect="10.1039/C2JM34479C, Tables I, III",
    )
    return s


def sample(key, folder):
    if key not in CASES:
        raise ValueError("unknown strain case")
    source = identity()
    if len(source["affinity"]) != 4 or set(source["threads"].values()) != {"1"}:
        raise ValueError("pin four CPUs and single-thread BLAS")
    start, cpu, load = perf_counter(), sum(os.times()[:4]), os.getloadavg()[0]
    atom, ion = ce_outer.restore(folder)
    shape, meta, swap = geometry(key)
    n, w = NORMALS.get(key, (None, 1))
    f = np.eye(3) if n is None else clamped(meta["cell_A"], n)
    meta.update(
        normal=n,
        multiplicity=w,
        F=f.tolist(),
        cation_order=cations(shape, swap),
        local_A=(shape[4] @ f.T * ce_host.ANGSTROM).tolist(),
        site_sha256=hashlib.sha256(
            np.hstack([shape[1] @ f.T, shape[2][:, None]]).tobytes()
        ).hexdigest(),
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        gas, host, ghost, audit = solve(shape, f, swap, pool)
    row, frame = ce_shells.optical(gas, host, ghost, atom)
    polarized(atom, host.mol, row, frame["host"], n)
    if source != identity():
        raise ValueError("source changed")
    return dict(
        key=key,
        structure=meta,
        ground=audit,
        source=source,
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        ion_reference=ion["reference"],
        basis=BASIS,
        aux=ce_outer.AUX,
        **row,
        wall_excluding_gas_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu,
        load=[load, os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    folder, destination, key = sys.argv[1:]
    result = sample(key, Path(folder))
    print(key, result["bands"]["bands_cm1"][:2], result["wall_excluding_gas_s"])
    ce_structure.dump(Path(destination) / f"{key}.json", result)
