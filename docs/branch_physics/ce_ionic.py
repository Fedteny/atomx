"""Hard empty-shell control at fixed, bond-valence-constrained geometries.

The normalized gas Ce 4f shell has priority. The Mg subspace consists of
all remaining independent components of Mg valence AOs after that projection.
These subspace populations depend on the projectors. They are neither Bader
charges nor oxidation numbers. Ground energy penalties never enter TDHF.
"""

from __future__ import annotations

import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh, qr

from atomx.constants import HARTREE_EV
from docs.branch_physics import (
    ce_bath,
    ce_defect,
    ce_environment,
    ce_joint,
    ce_mg,
    ce_project,
    ce_singlet,
    ce_structure,
    ce_valence,
)


def _basis(s, mo, first, second):
    """S-orthonormal first shell, then symmetric projection of second span."""
    if mo.shape != s.shape or not np.allclose(
        mo.T @ s @ mo, np.eye(len(s)), rtol=0, atol=1e-9
    ):
        raise ValueError("complete metric basis required")
    if not np.allclose(first.T @ s @ first, np.eye(first.shape[1]), rtol=0, atol=1e-9):
        raise ValueError("first shell must be S-orthonormal")
    other, retained, _ = ce_project._exclude(second, s, first)
    blocked = np.column_stack((first, other))
    # QR constructs a complement only. The original shell identities are
    # retained separately when taking traces over the constrained orbitals.
    q = qr(mo.T @ s @ blocked, mode="full")[0]
    free = mo @ q[:, blocked.shape[1] :]
    basis = np.column_stack((blocked, free))
    if np.linalg.norm(basis.T @ s @ basis - np.eye(len(s))) >= 1e-9:
        raise ArithmeticError("nonorthogonal empty-shell projector")
    return other, free, retained


def _population(s, occ, space):
    return float(2 * np.linalg.norm(space.T @ s @ occ) ** 2)


def _scf(mf, bath, q, seed):
    """Variational closed-shell SCF in a metric subspace and static bath.

    Report the PySCF RHF gradient convention 2 F_ai. An orthogonal
    rotation of both spin orbitals has directional derivative 4 F_ai.
    """
    from pyscf import lib

    s = mf.get_ovlp()
    n = mf.mol.nelectron // 2
    if not (
        mf.converged
        and mf.mol.nelectron == 2 * n
        and np.count_nonzero(mf.mo_occ == 2) == n
        and np.isrealobj(seed)
        and np.isrealobj(q)
        and np.isrealobj(bath)
    ):
        raise ValueError("real converged RHF reference required")
    if not (
        seed.shape == (len(s), n)
        and n < q.shape[1]
        and np.allclose(q.T @ s @ q, np.eye(q.shape[1]), atol=1e-9, rtol=0)
    ):
        raise ValueError("need metric frame with occupied and virtual orbitals")
    if (
        not mf.ce_fixed_bath
        or bath.ndim != 2
        or bath.shape[1] != len(s) * (len(s) + 1) // 2
    ):
        raise ValueError("require stationary packed external field")
    ref = np.asarray(mf.make_rdm1())
    f0 = mf.get_fock()
    h = mf.get_hcore()
    if np.linalg.svd(q.T @ s @ seed, compute_uv=False)[-1] < 1e-8:
        raise ArithmeticError("occupied projection singular")
    c = qr(q.T @ s @ seed, mode="economic")[0]
    diis = lib.diis.DIIS()
    diis.space = 10
    for _iteration in range(1, 61):
        occ = q @ c
        dm = lib.tag_array(2 * occ @ occ.T, mo_coeff=occ, mo_occ=np.full(n, 2.0))
        delta = np.asarray(dm) - ref
        # h includes the stationary bath potential. Only the incremental
        # source responds here, with its full derivative in the Fock matrix.
        z = bath @ ce_bath._pair(delta)
        f = h + mf.get_veff(mf.mol, dm) - lib.unpack_tril(bath.T @ z)
        block = q.T @ f @ q
        p = c @ c.T
        commutator = block @ p - p @ block
        if np.linalg.norm(commutator) < 1e-8:
            eps, u = eigh(block)
            if eps[n] > eps[n - 1] and np.linalg.norm(p - u[:, :n] @ u[:, :n].T) < 1e-6:
                break
        extrapolated = diis.update(block, commutator)
        c = eigh(extrapolated)[1][:, :n]
    else:
        raise ArithmeticError("constrained electronic or bath response not stationary")
    # Rebuild the gradient from the change of density without tagged DF
    # shortcuts. Independently compare to the absolute energy at fixed bath.
    g, v, pol = ce_singlet._field(mf, bath, delta)
    check = f0 + v
    energy = float(np.vdot(delta, f0 + 0.5 * g) + pol)
    err = abs(energy - (mf.energy_tot(dm=np.asarray(dm)) - mf.e_tot + pol))
    tangent = q.T @ check @ occ
    gradient = float(2 * np.linalg.norm(tangent - c @ (c.T @ tangent)))
    operator = float(np.linalg.norm(f - check))
    particles = float(np.trace(s @ dm))
    if not (
        gradient < 1e-7
        and err < 1e-8
        and operator < 1e-8
        and abs(particles - 2 * n) < 1e-9
        and np.linalg.norm(occ.T @ s @ occ - np.eye(n)) < 1e-9
    ):
        raise ArithmeticError("electronic constraint audit failed")
    return (
        occ,
        check,
        dict(
            cycles=_iteration,
            gradient_Ha=gradient,
            operator_error_Ha=operator,
            energy_check_Ha=float(err),
            change_Ha=energy,
            energy_Ha=float(mf.e_tot + energy),
            incremental_polarization_Ha=pol,
            gap_Ha=float(eps[n] - eps[n - 1]),
            electron_count=particles,
        ),
    )


def _experiment(mf, bath, first, second):
    s = mf.get_ovlp()
    mo = mf.mo_coeff
    original = mo[:, mf.mo_occ == 2]
    other, q, retained = _basis(s, mo, first, second)
    locked, fock, control = _scf(mf, bath, q, original)
    released, _, recovered = _scf(mf, bath, mo, locked)

    def pop(c):
        return dict(first=_population(s, c, first), second=_population(s, c, other))

    leakage = pop(locked)
    blocked = np.column_stack((first, other))
    normal = float(np.linalg.norm(2 * blocked.T @ fock @ locked))
    z = mo.T @ s
    dp = z @ (locked @ locked.T - original @ original.T) @ z.T
    dr = z @ (released @ released.T - original @ original.T) @ z.T
    if not (
        sum(leakage.values()) < 1e-16
        and control["change_Ha"] > -1e-8
        and abs(recovered["change_Ha"]) < 1e-8
        and np.linalg.norm(dr) < 1e-6
    ):
        raise ArithmeticError(
            "forbidden population, lower energy or changed reference after release"
        )
    return dict(
        dimensions=[first.shape[1], other.shape[1], q.shape[1]],
        min_second_metric=retained,
        original_population=pop(original),
        locked_population=leakage,
        released_population=pop(released),
        locked=control,
        released=recovered,
        forbidden_gradient_Ha=normal,
        locked_projector_change=float(np.linalg.norm(dp)),
        release_projector_error=float(np.linalg.norm(dr)),
        penalty_eV=control["change_Ha"] * HARTREE_EV,
    )


def solve(case):
    t = perf_counter()
    mf, _, bath, info = ce_defect.solve(case, constrained=True)
    molecule = mf.mol
    if not (
        molecule.nelectron == 106
        and molecule.atom_pure_symbol(9) == "Mg"
        and molecule.atom_nelec_core(9) == 10
    ):
        raise ValueError("expected 106-electron compensated CeO8Mg")
    gas, _ = ce_environment._reference(ce_environment.molecule(None))
    gas = ce_joint._reference(gas, ce_joint.AUXILIARIES[1])
    cg, _, _, proj = ce_project.project(gas, mf)
    first = np.pad(cg[:, :7], ((0, molecule.nao - len(cg)), (0, 0)))
    begin, end = molecule.aoslice_by_atom()[9, 2:]
    second = np.eye(molecule.nao)[:, begin:end]
    stage = perf_counter()
    report = _experiment(mf, bath, first, second)
    report.update(
        case=case,
        original=info,
        gas_4f_Ha=proj["gas_4f_Ha"],
        ground_and_projectors_s=stage - t,
        wall_s=perf_counter() - t,
    )
    return report


def source():
    data = ce_mg.identity()
    root = Path(__file__).resolve().parents[2]
    for p in (
        __file__,
        ce_valence.__file__,
        Path(ce_valence.__file__).with_suffix(".json"),
    ):
        file = Path(p).resolve()
        data["sha256"][str(file.relative_to(root))] = ce_structure.sha(file)
    return data


def run():
    inputs = source()
    if len(inputs["affinity"]) != 1 or set(inputs["threads"].values()) != {"1"}:
        raise RuntimeError("pin one core and use single-thread kernels")
    t, cpu = perf_counter(), process_time()
    load = [os.getloadavg()[0]]
    rows = {}
    for case in ce_defect.COORDINATIONS:
        row = solve(case)
        print(
            case,
            row["original_population"],
            row["penalty_eV"],
            row["wall_s"],
            flush=True,
        )
        rows[case] = row
        load.append(os.getloadavg()[0])
    if source() != inputs:
        raise ArithmeticError("inputs changed")
    return dict(
        source=inputs,
        results=rows,
        projectors=["gas Ce 4f", "S-projected Mg valence AO"],
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        load=load,
        load_ok=max(load) < 16,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[1], run())
