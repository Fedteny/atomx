"""Scalar closed-shell Ce V references for Ce:YAG attachment, in atomic units.

The embedded reference is CeO8(12−). One more electron gives Ce3+ on a
Y3+ site. The rest of the infinite lattice supplies a static formal-charge
potential. Only the explicit molecular electrons participate in exchange
and relaxation here. Neither total energy is an attachment energy.
"""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag

from atomx.properties.transitions.la_radial import ewald

_CE = "stuttgart rsc"
_AUX = "weigend"
_EWALD = (0.255, 35.0, 5.5)  # eta (1/bohr), real radius (bohr), Gmax/(2 eta)


def _oxygen_sites(cage):
    if np.iscomplexobj(cage):
        raise ValueError("expected real oxygen positions")
    xyz = np.asarray(cage, dtype=float)
    if xyz.shape != (8, 3) or not np.isfinite(xyz).all():
        raise ValueError("expected eight oxygen positions in bohr")
    coords = np.vstack([np.zeros(3), xyz])
    if len(np.unique(coords, axis=0)) != 9:
        raise ValueError("duplicated Ce or O site")
    return coords


def molecule(cage, *, oxygen_basis="6-31g"):
    """Spherical PySCF AO order, Ce first. Pass None for isolated Ce4+."""
    from pyscf import gto

    atoms = [("Ce", np.zeros(3))]
    basis = {"Ce": _CE}
    if cage is not None:
        atoms.extend(("O", xyz) for xyz in _oxygen_sites(cage)[1:])
        basis["O"] = oxygen_basis
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        charge=4 if cage is None else -12,
        basis=basis,
        ecp={"Ce": _CE},
        max_memory=2500,
        verbose=0,
    )
    if mol.atom_nelec_core(0) != 28 or mol.nelectron != (26 if cage is None else 106):
        raise ValueError("inconsistent Ce effective core or electron count")
    return mol


def _ionic_guess(gas, mol, oxygen_basis):
    """Project the occupied ionic direct sum into the cluster metric.

    O2− is a finite-basis initial guess only. Its occupied orbitals are
    unconstrained in the subsequent embedded SCF.
    """
    from pyscf import gto, scf

    oxygen = scf.RHF(gto.M(atom="O 0 0 0", basis=oxygen_basis, charge=-2, verbose=0))
    oxygen.chkfile = None
    oxygen.kernel()
    if not oxygen.converged:
        raise RuntimeError("oxygen initial guess did not converge")
    occ = block_diag(gas.mo_coeff[:, :13], *([oxygen.mo_coeff[:, :5]] * 8))
    gram = occ.T @ mol.intor_symmetric("int1e_ovlp") @ occ
    return 2 * occ @ np.linalg.solve(gram, occ.T)


def _reference(mol, *, potential=None, sites=None, dm0=None):
    from pyscf import scf

    mf = scf.RHF(mol).density_fit(auxbasis=_AUX)
    if potential is not None:
        # Ewald.at and potential_matrix act on positive test charges.
        h = mf.get_hcore() - potential
        enuc = mol.energy_nuc() + mol.atom_charges() @ sites
        mf.get_hcore = lambda *args: h
        mf.energy_nuc = lambda: enuc
    mf.chkfile = None
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError("unconverged Ce reference")
    n = mol.nelectron // 2
    c = mf.mo_coeff
    grad = np.linalg.norm(2 * c[:, n:].T @ mf.get_fock() @ c[:, :n])
    gap = mf.mo_energy[n] - mf.mo_energy[n - 1]
    if not (grad < 1e-6 and gap > 0 and np.all(mf.mo_occ[:n] == 2)):
        raise RuntimeError("nonstationary or ungapped closed shell")
    basis = [mol._basis, mol._ecp, mf.with_df.auxmol._basis]
    return mf, dict(
        nao=mol.nao,
        naux=mf.with_df.get_naoaux(),
        basis_sha256=hashlib.sha256(
            json.dumps(basis, sort_keys=True).encode()
        ).hexdigest(),
        electrons=mol.nelectron,
        cycles=mf.cycles,
        energy_Ha=mf.e_tot,
        gradient_Ha=grad,
        gap_Ha=gap,
        mulliken_charges=mf.mulliken_pop(verbose=0)[1].tolist(),
    )


def solve(
    cell,
    sites,
    charges,
    cage,
    *,
    boundary=None,
    boundary_sites=None,
    original_cage=None,
    oxygen_basis="6-31g",
):
    """Return gas, cluster DF-RHF fields and diagnostics for the same Ce core.

    Coordinates in bohr. Remove the original Y and O8 point sources exactly
    once, even for a displaced quantum cage. Optional boundary is a short-range
    one-electron correction in the cluster AO basis (Ha), added only to hcore.
    For an electrostatic change also supply the potential increment for a
    positive unit charge at each quantum atom as boundary_sites (Ce then O).
    """
    import pyscf

    start = perf_counter()
    if cage is None:
        raise ValueError("expected eight oxygen positions in bohr")
    omitted = _oxygen_sites(cage if original_cage is None else original_cage)
    field = ewald([cell] * 3, sites, charges, omitted, *_EWALD)
    if (
        np.count_nonzero(field.omit & (field.charges == -2)) != 8
        or np.count_nonzero(field.omit & (field.charges == 3)) != 1
        or not np.all(field.charges[np.linalg.norm(field.points, axis=1) < 1e-9] == 3)
    ):
        raise ValueError("expected a central Y3+ and eight O2− point sources")
    mol = molecule(cage, oxygen_basis=oxygen_basis)
    if boundary is not None:
        boundary = np.asarray(boundary)
        if (
            boundary.shape != (mol.nao, mol.nao)
            or not np.isrealobj(boundary)
            or not np.isfinite(boundary).all()
            or not np.allclose(boundary, boundary.T, rtol=0, atol=1e-11)
        ):
            raise ValueError("expected a real symmetric AO boundary operator")
    u = field.at(mol.atom_coords())
    if boundary_sites is not None:
        du = np.asarray(boundary_sites)
        if (
            boundary is None
            or du.shape != u.shape
            or not np.isrealobj(du)
            or not np.isfinite(du).all()
        ):
            raise ValueError(
                "boundary sites require an AO operator and nine real potentials"
            )
        u += du
    v = field.potential_matrix(mol)
    if boundary is not None:
        v -= boundary  # -v is added to hcore
    t1 = perf_counter()
    gas, gas_info = _reference(molecule(None))
    t2 = perf_counter()
    cluster, info = _reference(
        mol,
        potential=v,
        sites=u,
        dm0=_ionic_guess(gas, mol, oxygen_basis),
    )
    t3 = perf_counter()
    return (
        gas,
        cluster,
        dict(
            pyscf=pyscf.__version__,
            Ce_basis_ecp=_CE,
            O_basis=oxygen_basis,
            JK_aux=_AUX,
            ewald_settings=_EWALD,
            real_sites=len(field.charges),
            reciprocal_pairs=len(field.reciprocal),
            site_potential_Ha=u.tolist(),
            boundary=boundary is not None,
            site_correction=boundary_sites is not None,
            boundary_sha256=None
            if boundary is None
            else hashlib.sha256(
                np.asarray(boundary, dtype="<f8").tobytes()
            ).hexdigest(),
            gas=gas_info,
            cluster=info,
            wall_s=dict(ewald=t1 - start, gas=t2 - t1, cluster=t3 - t2),
        ),
    )
