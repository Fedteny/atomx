"""Ce(III) oxygen basis and matched ghost-reference test at fixed JKfit.

A scalar mean-field attachment calculation. Subtract the crystal and
isolated Ce(IV) Fock operators in equally large AO spaces. The ghost
calculation removes all external fields, oxygen nuclei, and oxygen
electrons. The physical 24-state ion, crystal and optical operator stay
unchanged. This counterpoise diagnostic is not a total binding energy.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_angles,
    ce_environment,
    ce_host,
    ce_ion,
    ce_joint,
    ce_modes,
    ce_project,
    ce_vertex,
    transfer,
)

BASIS = (*ce_joint.ORBITALS, "def2-qzvp")
AUX = ce_joint.AUXILIARIES[1]
ROOT = Path(__file__).resolve().parent


def _bare(gas, cluster):
    """Zero-pad the Ce density in the cluster's AO order."""
    n = gas.mol.nao
    if cluster.mol.nao < n or not np.allclose(
        cluster.get_ovlp()[:n, :n], gas.get_ovlp(), rtol=0, atol=1e-12
    ):
        raise ValueError("changed Ce functions")
    return np.pad(gas.make_rdm1(), ((0, cluster.mol.nao - n),) * 2)


def _ghost(gas, cluster):
    """Same basis, coordinates and fitting functions as the full CeO8 cluster."""
    from pyscf import gto, scf

    m = cluster.mol
    if (
        m.natm != 9
        or list(m.atom_charges()) != [30] + [8] * 8
        or m.nelectron != 106
        or gas.mol.nelectron != 26
        or gas.with_df.auxbasis != AUX
        or cluster.with_df.auxbasis != AUX
    ):
        raise ValueError("expected matched JKfit Ce and CeO8 references")
    coords = m.atom_coords()
    ghost = gto.M(
        atom=[("Ce", coords[0])] + [("ghost-O", x) for x in coords[1:]],
        basis={"Ce": m._basis["Ce"], "ghost-O": m._basis["O"]},
        ecp={"Ce": ce_environment._CE},
        charge=4,
        unit="bohr",
        verbose=0,
        max_memory=m.max_memory,
    )
    if not (
        ghost.nelectron == 26
        and np.array_equal(ghost.atom_charges(), [30] + [0] * 8)
        and ghost._ecp == gas.mol._ecp
    ):
        raise ValueError("changed Ce core or ghost charge")
    trial = scf.RHF(ghost).density_fit(auxbasis=AUX)
    trial.chkfile = None
    trial.conv_tol, trial.conv_tol_grad = gas.conv_tol, gas.conv_tol_grad
    dm = _bare(gas, trial)
    trial.kernel(dm0=dm)
    audit = ce_joint._audit(trial, AUX)
    for ref, copy in [(m, ghost), (cluster.with_df.auxmol, trial.with_df.auxmol)]:
        if (
            ref.nao != copy.nao
            or ref._basis["O"] != copy._basis["GHOST-O"]
            or ref._basis["Ce"] != copy._basis["Ce"]
            or not np.allclose(
                ref.intor_symmetric("int1e_ovlp"),
                copy.intor_symmetric("int1e_ovlp"),
                atol=1e-12,
                rtol=0,
            )
        ):
            raise ValueError("ghost and cluster orbital or auxiliary space differs")
    return trial, audit, dm


def _field(gas, mf):
    """Transport both endpoints through the same signed 4f + 5d frame."""
    cg, cc, parts, proj = ce_project.project(gas, mf)
    active, dress = ce_host.dress(mf, cc)
    fc = mf.get_fock()
    parts["hybridization"] = active.T @ fc @ active - cc.T @ fc @ cc
    field = sum(parts.values())
    direct = active.T @ fc @ active - cg.T @ gas.get_fock() @ cg
    closure = np.max(abs(field - direct))
    if not closure < 1e-10:
        raise ArithmeticError("incorrect transported Fock difference")
    report = dict(
        projection=proj,
        hybridization=dress,
        closure_Ha=float(closure),
        centroids_cm1={k: ce_host._summary(v) for k, v in parts.items()},
        net_cm1=ce_host._summary(field),
    )
    return field, cg, active, report, parts


def _correction(gas, ref):
    ghost, audit, dm = _ghost(gas, ref)
    field, cg, active, details, _ = _field(gas, ghost)
    bare = np.pad(cg, ((0, len(active) - len(cg)), (0, 0)))
    # At fixed density and with the same Ce nuclear potential the first
    # difference is solely from the extra JK fitting functions on ghosts.
    f0 = ghost.get_fock(dm=dm)
    aux = bare.T @ f0 @ bare - cg.T @ gas.get_fock() @ cg
    core = bare.T @ (ghost.get_fock() - f0) @ bare
    details.update(
        reference=audit,
        core_energy_change_Ha=float(ghost.e_tot - gas.e_tot),
        additional_auxiliary_cm1=ce_host._summary(aux),
        core_readjustment_cm1=ce_host._summary(core),
    )
    return field, active, details


def evaluate(basis, ion):
    """One host and one matched ghost SCF. No observed band data."""
    if basis not in BASIS:
        raise ValueError("unregistered O basis")
    start = perf_counter()
    shape = ce_angles.geometry("B_dir")
    gas0, ref0, initial = ce_joint._initial(shape, basis)
    # Keep the large JKfit tensors in memory, without raising the worker
    # allowance of 9 GiB. The Weigend solution only seeds the JKfit SCF.
    ref0.mol.max_memory = 4200
    gas, ref = (ce_joint._reference(x, AUX) for x in (gas0, ref0))
    del gas0, ref0
    reports = dict(gas=ce_joint._audit(gas, AUX), unpolarized=ce_joint._audit(ref, AUX))
    t1 = perf_counter()
    print(basis, "prepared", t1 - start, flush=True)
    correction, ghost_active, ghost = _correction(gas, ref)
    t2 = perf_counter()
    print(basis, "ghost", t2 - t1, flush=True)
    cluster, _, reports["bath"] = ce_modes.polarize(ref, 0.75, geometry=shape)
    reports["polarized"] = ce_joint._audit(cluster, AUX)
    field, cg, active, host, parts = _field(gas, cluster)
    orbs, bsp, diag = ion
    bands = {}
    for name, op in (("original", field), ("counterpoise", field - correction)):
        h = np.diag(diag) + ce_project.lift(op, orbs, bsp)
        bands[name] = ce_vertex._bands(cluster, active, orbs, bsp, h)
    bare = {k: ce_project.lift(v, orbs, bsp) for k, v in parts.items()}
    operators = dict(
        original=bare,
        counterpoise=dict(bare, minus_ghost=-ce_project.lift(correction, orbs, bsp)),
    )
    overlaps = ce_project.radial_overlap(gas, cg, orbs, bsp)
    elapsed = perf_counter() - start
    print(basis, "finished", elapsed, flush=True)
    return (
        dict(
            initial=initial,
            references=reports,
            host=host,
            ghost=ghost,
            radial_overlap=overlaps,
            corrected_cm1=ce_host._summary(field - correction),
            bands=bands,
            timing=dict(
                wall_s=elapsed,
                preparation_s=t1 - start,
                ghost_s=t2 - t1,
                peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        ),
        (active, ghost_active),
        operators,
    )


def _pair_shift(left, right, delta):
    """Partition an exact pair energy shift without a path or phase convention.

    For two eigenspaces L, R of scalar energies a, b,
    (b-a) L^† R = L^† (H_right - H_left) R. Project each term on
    L^† R with the real Hilbert-Schmidt inner product. Rotations within
    either pair cancel, and the components sum to the finite shift.
    """
    overlap = left.conj().T @ right
    norm = float(np.vdot(overlap, overlap).real)
    if overlap.shape != (2, 2) or not 1e-10 < norm <= 2 + 1e-10:
        raise ValueError("unresolved Kramers pair correspondence")
    shifts = {
        k: float(np.vdot(overlap, left.conj().T @ v @ right).real / norm)
        for k, v in delta.items()
    }
    return shifts, norm / 2


def _increments(operators, rows, diag):
    """Partition the two energy-ordered band shifts in the fixed ion frame."""
    result = {}
    for a, b in zip(BASIS[:-1], BASIS[1:], strict=True):
        result[b] = {}
        for label, first in operators[a].items():
            second = operators[b][label]
            delta = {k: second[k] - v for k, v in first.items()}
            x, y = [
                np.linalg.eigh(np.diag(diag) + sum(op.values()))[1]
                for op in (first, second)
            ]
            shifts, overlaps = [], []
            for j in (0, 14, 16):
                shift, w = _pair_shift(x[:, j : j + 2], y[:, j : j + 2], delta)
                shifts.append(shift)
                overlaps.append(w)
            terms = {
                k: [float((r[k] - shifts[0][k]) * HARTREE_CM1) for r in shifts[1:]]
                for k in delta
            }
            bands = np.subtract(
                rows[b]["bands"][label]["bands_cm1"][:2],
                rows[a]["bands"][label]["bands_cm1"][:2],
            )
            if not np.allclose(
                np.sum(list(terms.values()), axis=0), bands, rtol=0, atol=1e-7
            ):
                raise ArithmeticError("inconsistent finite band shifts")
            result[b][label] = dict(
                previous=a,
                ion_pair_overlap2=overlaps,
                terms_cm1=terms,
                bands_cm1=bands.tolist(),
            )
    return result


def _principal_angles(frames):
    """Squared cosines of the principal angles (full AO cross metric)."""
    from pyscf import gto

    coords = ce_angles.geometry("B_dir")[4][:8]
    mols = {b: ce_environment.molecule(coords, oxygen_basis=b) for b in BASIS}
    result = {}
    for a, b in zip(BASIS[:-1], BASIS[1:], strict=True):
        s = gto.intor_cross("int1e_ovlp", mols[a], mols[b])
        result[b] = {}
        for label, left, right in zip(
            ("host", "ghost"), frames[a], frames[b], strict=True
        ):
            w = np.linalg.svd(left.T @ s @ right, compute_uv=False) ** 2
            if len(w) != 12 or not np.max(w) < 1 + 1e-10:
                raise ArithmeticError("invalid cross-basis subspace metric")
            result[b][label] = w.tolist()
    return result


def provenance():
    source = ce_joint.provenance()
    for path in (Path(__file__).resolve(), ROOT / "ce_joint.json"):
        source["sha256"][str(path.relative_to(ROOT.parents[1]))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    source.update(
        baseline="b434e3cc7f3e0cad4639241a9235f858f4a797e0",
        oxygen_basis=BASIS,
        auxiliary_basis=AUX,
    )
    return source


def _baseline(ion, rows):
    joint = json.loads((ROOT / "ce_joint.json").read_text())
    if any(
        ion[k] != joint["ions"]["100"][k]
        for k in ("reference", "lines", "lmax", "cutoff_Ha")
    ):
        raise ArithmeticError("changed gas reference")
    errors = {}
    for b in ce_joint.ORBITALS:
        saved = joint["hosts"][b]["results"][AUX]
        for k in ("gas", "polarized"):
            if (
                saved["references"][k]["basis_sha256"]
                != rows[b]["references"][k]["basis_sha256"]
            ):
                raise ArithmeticError("changed scalar basis")
        errors[b] = {}
        for k, limit in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            delta = np.max(
                abs(
                    np.asarray(rows[b]["bands"]["original"][k])
                    - saved["predictions"]["100"][k]
                )
            )
            if not delta < limit:
                raise ArithmeticError("host endpoint changed")
            errors[b][k] = float(delta)
    return errors


def run(db):
    source = provenance()
    if len(source["affinity"]) != 2 or any(
        t != "1" for t in source["threads"].values()
    ):
        raise RuntimeError("pin two cores with one thread per library")
    start = perf_counter()
    cpu = os.times()
    load = [os.getloadavg()[0]]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        orbs, bsp, diag, ion = pool.submit(
            ce_ion.solve, 100, ce_joint.LMAX, ce_joint.CUTOFF_HA
        ).result()
    t1 = perf_counter()
    print("Ce IV", t1 - start, flush=True)
    load.append(os.getloadavg()[0])
    rows = {}
    frames = {}
    operators = {}
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        jobs = {b: pool.submit(evaluate, b, (orbs, bsp, diag)) for b in reversed(BASIS)}
        for b in BASIS:
            rows[b], frames[b], operators[b] = jobs[b].result()
    overlaps = _principal_angles(frames)
    errors = _baseline(ion, rows)
    increments = _increments(operators, rows, diag)
    obs = ce_vertex.score(ion, db)
    for row in rows.values():
        for pred in row["bands"].values():
            pred.update(transfer._score_pair(pred["bands_cm1"], obs))
    load.append(os.getloadavg()[0])
    timing = dict(
        wall_s=perf_counter() - start,
        atomic_stage_s=t1 - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        max_child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    if provenance() != source:
        raise RuntimeError("source changed during measurement")
    return dict(
        source=source,
        ion=ion,
        results=rows,
        increments=increments,
        subspace_overlaps=overlaps,
        baseline_max_difference=errors,
        timing=timing,
    )


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
