"""Local Ce(IV)–Mg(II) defect in an otherwise pristine YAG host.

One Al is promoted into the CeO8 quantum region, either as Mg or as the
uncompensated Al control. All 106 electrons are variational. The ten-center
region and the other thirteen large cores replace their original point
charges once. Energies are in Ha and coordinates in bohr except where noted.
"""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_bath,
    ce_host,
    ce_joint,
    ce_project,
    ce_yag,
)
from docs.branch_physics import (
    ce_environment as env,
)

_SHELLS = {"octahedral": 6, "tetrahedral": 4}
_CORE = "stuttgart rlc"


def site(shape, coordination):
    """One representative of the nearest complete parent Al site orbit."""
    if coordination not in _SHELLS:
        raise ValueError("choose octahedral or tetrahedral Al")
    cell, sites, q, old, _, atoms = shape
    ion = np.flatnonzero(np.asarray(atoms) == "Al")
    d = sites[q == -2][None, :, :] - old[ion, None, :]
    d = np.linalg.norm(d - cell * np.rint(d / cell), axis=-1) * ce_host.ANGSTROM
    # YAG first-shell Al-O distances are 1.77 or 1.93 A. Next is >3.3 A.
    cn = (d < 2.5).sum(axis=1)
    if not np.all(np.isin(cn, (4, 6))) or len(ion) != 10:
        raise ValueError("incomplete parent aluminium coordination")
    candidates = ion[cn == _SHELLS[coordination]]
    if not len(candidates):
        raise ValueError("missing target shell")
    r = np.linalg.norm(old[candidates], axis=1)
    nearest = candidates[abs(r - min(r)) < 1e-9]
    if len(nearest) != (4 if coordination == "octahedral" else 2):
        raise ValueError("incomplete substitution orbit")
    # Lexicographic representative in the fixed cubic axes.
    return int(min(nearest, key=lambda i: tuple(np.round(old[i], 10)))), nearest


def region(shape, index, species, basis):
    """QM + 13 cores. Keep the same large-core family at the substituted site."""
    from pyscf import gto

    _, _, _, _, new, atoms = shape
    if species not in ("Mg", "Al") or index not in range(8, 18) or atoms[index] != "Al":
        raise ValueError("expected a single Al site with Mg or Al")
    inner = env.molecule(new[:8], oxygen_basis=basis)
    ion = gto.M(
        atom=[(species, new[index])],
        unit="Bohr",
        basis=_CORE,
        ecp=_CORE,
        charge=2 if species == "Mg" else 3,
        verbose=0,
    )
    mol = inner + ion
    mol.max_memory = 2500
    rest = [(atoms[i], new[i]) for i in range(8, len(atoms)) if i != index]
    boundary = gto.M(
        atom=rest,
        unit="Bohr",
        verbose=0,
        charge=39,
        ecp=ce_host.CORES,
        basis={s: [[0, [1.0, 1.0]]] for s in ce_host.CORES},
    )
    if (
        mol.nelectron != 106
        or mol.natm != 10
        or mol.atom_nelec_core(9) != 10
        or boundary.natm != 13
        or np.any(boundary.atom_charges() != 3)
    ):
        raise ArithmeticError("wrong partition of the compensated cluster")
    return inner, mol, boundary


def _core(mol, ions):
    """External core potential for an electron and potentials for QM nuclei."""
    q = ions.atom_charges()
    coords = ions.atom_coords()
    short = (mol + ions).intor(
        "ECPscalar", hermi=1, shls_slice=(0, mol.nbas, 0, mol.nbas)
    )
    short -= mol.intor("ECPscalar", hermi=1)
    bare = mol.intor("int1e_grids", hermi=1, grids=coords)
    return short - np.einsum("i,ijk->jk", q, bare), (
        1 / cdist(mol.atom_coords(), coords)
    ) @ q


def _bath(mol, ions, shape, radius):
    """Whiten the electronic field and defect source by the same Hessian."""
    cell, s, q, old, _, _ = shape
    points = ce_bath._centers(cell, s, q, old[:8], radius)
    eps = ce_yag.EPS_ELECTRONIC
    alpha = 3 * cell**3 / (4 * np.pi * 96) * (eps - 1) / (eps + 2)
    a = ce_bath._dipoles(points, alpha)
    const = ce_bath._sources(points, mol.atom_coords(), mol.atom_charges())
    const += ce_bath._sources(points, ions.atom_coords(), ions.atom_charges())
    const -= ce_bath._sources(
        points, np.vstack((np.zeros(3), old)), np.repeat([3.0, -2.0, 3.0], [1, 8, 14])
    )
    l = cholesky(a, lower=True)
    field = ce_bath._fields(mol, points)
    return (
        a,
        const,
        field,
        solve_triangular(l, const, lower=True),
        solve_triangular(l, field, lower=True),
    )


def _stationary(ref, ions, shape, radius):
    """Optimize the static exterior, then freeze its derivative for the Hessian."""
    from pyscf import lib

    if not ref.converged or hasattr(ref, "ce_fixed_bath"):
        raise ValueError("expected a stationary bare reference")
    t = perf_counter()
    a, const, field, u, bath = _bath(ref.mol, ions, shape, radius)
    h = ref.get_hcore()
    enuc = ref.energy_nuc()
    trial = ref.copy()
    trial.scf_summary = {}
    h0 = h - lib.unpack_tril(bath.T @ u)
    trial.get_hcore = lambda *args: h0
    trial.energy_nuc = lambda: enuc - 0.5 * (u @ u)

    def induced(mol, dm, *args, **kwargs):
        return ref.get_veff(mol, dm) - lib.unpack_tril(
            bath.T @ (bath @ ce_bath._pair(dm))
        )

    trial.get_veff = induced
    trial.kernel(dm0=ref.make_rdm1())
    if not trial.converged:
        raise ArithmeticError("compensated ion and dipoles failed to converge")
    dm = trial.make_rdm1()
    # Reconstruct independently from the unwhitened field and explicit A.
    rhs = const + field @ ce_bath._pair(dm)
    mu = np.linalg.solve(a, rhs)
    residual = np.linalg.norm(a @ mu - rhs)
    energy = -0.5 * float(mu @ rhs)
    hstat = h - lib.unpack_tril(field.T @ mu)
    del trial.get_veff
    trial.get_hcore = lambda *args: hstat
    trial.energy_nuc = lambda: enuc + 0.5 * (mu @ a @ mu) - mu @ const
    trial.ce_fixed_bath = True
    gradient = np.linalg.norm(
        trial.get_grad(trial.mo_coeff, trial.mo_occ, trial.get_fock())
    )
    err = max(
        abs(trial.e_tot - trial.energy_tot(dm=dm)),
        abs(trial.e_tot - ref.energy_tot(dm=dm) - energy),
    )
    if not (residual < 1e-10 and gradient < 1e-6 and err < 1e-8):
        raise ArithmeticError("nonstationary dipole or electron reference")
    return (
        trial,
        bath,
        dict(
            gradient_Ha=float(gradient),
            dipole_residual=float(residual),
            energy_check_Ha=float(err),
            polarization_Ha=energy,
            radius_cell=radius,
            oxygen_count=len(a) // 3,
            cycles=trial.cycles,
            energy_Ha=float(trial.e_tot),
            max_dipole_au=float(np.linalg.norm(mu.reshape(-1, 3), axis=1).max()),
            mulliken_charges=trial.mulliken_pop(verbose=0)[1].tolist(),
            wall_s=perf_counter() - t,
        ),
    )


def solve(
    species="Mg",
    coordination="octahedral",
    *,
    basis="def2-svp",
    exafs=True,
    aux="def2-universal-jkfit",
    radius=0.75,
):
    """Return converged closed shell, dressed Ce orbitals and the response field."""
    from pyscf import gto

    t = perf_counter()
    if aux not in ce_joint.AUXILIARIES:
        raise ValueError("unregistered density fitting basis")
    shape = ce_host.geometry(exafs)
    index, orbit = site(shape, coordination)
    inner, mol, ions = region(shape, index, species, basis)
    cell, sites, q, old, new, _ = shape
    # Exclude the original coordinates even when their replacements moved.
    host = ewald([cell] * 3, sites, q, np.vstack((np.zeros(3), old)), *env._EWALD)
    removed = host.charges[host.omit]
    defect = int(mol.charge + ions.charge - removed.sum())
    if (
        len(removed) != 23
        or removed.sum() != 29
        or defect != (0 if species == "Mg" else 1)
    ):
        raise ArithmeticError("inconsistent defect charge")
    ext, point = _core(mol, ions)
    potential = host.potential_matrix(mol) - ext
    nuclei = host.at(mol.atom_coords()) + point
    gas, _ = env._reference(env.molecule(None))
    dm = env._ionic_guess(gas, inner, basis)
    dm = np.pad(dm, ((0, mol.nao - inner.nao),) * 2)
    if abs(np.trace(dm @ mol.intor_symmetric("int1e_ovlp")) - 106) > 1e-8:
        raise ArithmeticError("ionic initialization mismatch")
    ref, report = env._reference(mol, potential=potential, sites=nuclei, dm0=dm)
    if aux != env._AUX:
        gas, ref = (ce_joint._reference(base, aux) for base in (gas, ref))
        report = dict(ce_joint._audit(ref, aux), starting_reference=report)
    report["gas"] = ce_joint._audit(gas, aux)
    mf, bath, report["bath"] = _stationary(ref, ions, shape, radius)
    report["stationary"] = ce_joint._audit(mf, aux)
    _, cc, _, report["projection"] = ce_project.project(gas, mf)
    active, report["hybridization"] = ce_host.dress(mf, cc)
    ecp = {s: gto.basis.load_ecp(b, s) for s, b in ce_host.CORES.items()}
    report.update(
        species=species,
        coordination=coordination,
        geometry="EXAFS" if exafs else "host",
        basis=basis,
        auxbasis=aux,
        site_basis_ecp=_CORE,
        site_index=index,
        orbit=orbit.tolist(),
        defect_charge=defect,
        site_A=(new[index] * ce_host.ANGSTROM).tolist(),
        ewald_omitted=len(removed),
        ewald=env._EWALD,
        core_sha256=hashlib.sha256(
            json.dumps(ecp, sort_keys=True).encode()
        ).hexdigest(),
        potential_sha256=hashlib.sha256(potential.astype("<f8").tobytes()).hexdigest(),
        wall_s=perf_counter() - t,
    )
    return mf, active, bath, report
