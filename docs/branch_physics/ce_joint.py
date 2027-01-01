"""Matched scalar CeO8 host and relativistic Ce IV radial convergence.

The three factors are crossed. Scalar references for distinct auxiliaries
are reoptimized on both endpoints. The relativistic ion's radial basis is
varied at fixed angular cap and virtual energy cutoff. Each spinor lift
uses its own radial phase, energy reference and unscaled host operator.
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
from scipy.spatial.distance import cdist

from docs.branch_physics import (
    ce_angles,
    ce_environment,
    ce_host,
    ce_ion,
    ce_modes,
    ce_project,
    ce_vertex,
    transfer,
)

ORBITALS = ("def2-svp", "def2-tzvp")
AUXILIARIES = ("weigend", "def2-universal-jkfit")
RADIAL = (50, 80, 100)
LMAX = 20
CUTOFF_HA = 3200.0
FULL = "four-index"


def _reference(base, aux):
    """Change the JK representation only, using the same external Hamiltonian.

    Restart from the stationary unpolarized Weigend solution. First converge
    the new gas/cluster reference, then reoptimize the exterior with that JK.
    """
    from pyscf import scf

    if not base.converged or hasattr(base, "ce_fixed_bath"):
        raise ValueError("require the converged pre-bath solution")
    mol = base.mol
    mf = scf.RHF(mol)
    if aux == FULL:
        pairs = mol.nao * (mol.nao + 1) // 2
        if 8 * pairs * (pairs + 1) // 2 > 1024**3:
            raise MemoryError("packed full integrals exceed 1 GiB")
        # Force in-core, eightfold packing. Never construct an unpacked ERI.
        mf._eri = mol.intor("int2e", aosym="s8")
    elif aux == AUXILIARIES[1]:
        mf = mf.density_fit(auxbasis=aux)
    else:
        raise ValueError("unsupported alternate JK representation")
    h = base.get_hcore().copy()
    enuc = base.energy_nuc()
    mf.get_hcore = lambda *args: h
    mf.energy_nuc = lambda: enuc
    mf.chkfile = None
    mf.conv_tol, mf.conv_tol_grad = base.conv_tol, base.conv_tol_grad
    mf.kernel(dm0=base.make_rdm1())
    if not mf.converged:
        raise ArithmeticError("unconverged alternate JK")
    return mf


def _audit(mf, aux):
    """Record and check the stationary closed-shell solution in the AO metric."""
    n = mf.mol.nelectron // 2
    if not mf.converged or not np.array_equal(np.flatnonzero(mf.mo_occ), np.arange(n)):
        raise ValueError("require a converged Aufbau reference")
    c = mf.mo_coeff
    gradient = np.linalg.norm(2 * c[:, n:].T @ mf.get_fock() @ c[:, :n])
    gap = mf.mo_energy[n] - mf.mo_energy[n - 1]
    if not (gradient < 1e-6 and gap > 0):
        raise ArithmeticError("nonstationary or ungapped reference")
    if aux == FULL:
        if hasattr(mf, "with_df") or mf._eri is None:
            raise ValueError("expected in-core four-index HF")
        basis = None
        naux = 0
    else:
        if mf.with_df.auxbasis != aux:
            raise ValueError("wrong density fitting basis")
        basis = mf.with_df.auxmol._basis
        naux = mf.with_df.get_naoaux()
    key = [mf.mol._basis, mf.mol._ecp, basis]
    return dict(
        electrons=mf.mol.nelectron,
        nao=mf.mol.nao,
        naux=naux,
        packed_bytes=mf._eri.nbytes if aux == FULL else 0,
        basis_sha256=hashlib.sha256(
            json.dumps(key, sort_keys=True).encode()
        ).hexdigest(),
        cycles=mf.cycles,
        energy_Ha=mf.e_tot,
        gradient_Ha=float(gradient),
        gap_Ha=float(gap),
    )


def _initial(shape, basis):
    cell, sites, q, old, new, atoms = shape
    mol = ce_environment.molecule(new[:8], oxygen_basis=basis)
    boundary = ce_host.cation_field(mol, atoms[8:], old[8:], new[8:])
    xyz = mol.atom_coords()
    potential = 3 * (1 / cdist(xyz, new[8:]) - 1 / cdist(xyz, old[8:])).sum(axis=1)
    return ce_environment.solve(
        cell,
        sites,
        q,
        new[:8],
        original_cage=old[:8],
        boundary=boundary,
        boundary_sites=potential,
        oxygen_basis=basis,
    )


def _predict(refs, aux, shape, ions):
    start = perf_counter()
    if aux == AUXILIARIES[0]:
        gas, ref = refs
    else:
        gas, ref = (_reference(x, aux) for x in refs)
    reports = dict(gas=_audit(gas, aux), cluster=_audit(ref, aux))
    cluster, _, reports["bath"] = ce_modes.polarize(ref, 0.75, geometry=shape)
    reports["polarized"] = _audit(cluster, aux)
    cg, cc, parts, projection = ce_project.project(gas, cluster)
    active, dress = ce_host.dress(cluster, cc)
    fc = cluster.get_fock()
    parts["hybridization"] = active.T @ fc @ active - cc.T @ fc @ cc
    field = sum(parts.values())
    results = {}
    for ns, (orbs, bsp, diag) in ions.items():
        h = np.diag(diag) + ce_project.lift(field, orbs, bsp)
        bands = ce_vertex._bands(cluster, active, orbs, bsp, h)
        bands["radial_overlap"] = ce_project.radial_overlap(gas, cg, orbs, bsp)
        results[ns] = bands
    return dict(
        references=reports,
        projection=projection,
        hybridization=dress,
        centroids_cm1={k: ce_host._summary(v) for k, v in parts.items()},
        predictions=results,
        wall_s=perf_counter() - start,
    )


def _host(basis, ions):
    """One preparation shared across all radial resolutions, using no fitted data."""
    if basis not in ORBITALS:
        raise ValueError("unsupported O basis")
    start = perf_counter()
    shape = ce_angles.geometry("B_dir")
    gas, cluster, initial = _initial(shape, basis)
    initial_s = perf_counter() - start
    auxes = (*AUXILIARIES, FULL) if basis == ORBITALS[0] else AUXILIARIES
    rows = {}
    for aux in auxes:
        rows[aux] = _predict((gas, cluster), aux, shape, ions)
        print(basis, aux, rows[aux]["wall_s"], flush=True)
    return dict(
        initial=initial,
        initial_s=initial_s,
        results=rows,
        wall_s=perf_counter() - start,
        worker_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _observables(record):
    x, y = record["bands_cm1"][:2]
    return np.array([x, y, y - x])


def increments(grid):
    """All forward differences, preserving axis order including singleton axes.

    Coordinates are (O basis, JK auxiliary, ns, observable). A difference
    axis runs over adjacent pairs from the same ordered coordinate list.
    """
    x = np.asarray(grid)
    names = ("oxygen", "auxiliary", "radial")
    if (
        x.shape != (len(ORBITALS), len(AUXILIARIES), len(RADIAL), 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("incomplete three-factor grid")
    out = {}
    for mask in range(1, 8):
        y = x
        factors = []
        for axis, name in enumerate(names):
            if (mask >> axis) & 1:
                factors.append(name)
                y = np.diff(y, axis=axis)
        out["_".join(factors)] = y.tolist()
    return out


def contrasts(hosts):
    def at(basis, aux):
        p = hosts[basis]["results"][aux]["predictions"]
        return np.stack([_observables(p[str(n)]) for n in RADIAL])

    grid = np.array([[at(b, a) for a in AUXILIARIES] for b in ORBITALS])
    direct = at(ORBITALS[0], FULL)
    return dict(
        axes=dict(
            oxygen=ORBITALS,
            auxiliary=AUXILIARIES,
            radial=RADIAL,
            observables=["band1", "band2", "spacing"],
        ),
        values_cm1=grid.tolist(),
        increments_cm1=increments(grid),
        svp_df_minus_four_index_cm1=(grid[0] - direct).tolist(),
    )


def provenance():
    source = ce_angles.provenance()
    root = Path(__file__).resolve().parents[2]
    for name in ("ce_refine.py", "ce_refine.json", "ce_joint.py"):
        path = Path(__file__).resolve().with_name(name)
        source["sha256"][str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    source.update(
        baseline="24c1d9ec04e54d70911a58a002cd60eb48f2339b",
        geometry_case="B_dir",
        oxygen_A=(ce_angles.geometry("B_dir")[4][:8] * ce_host.ANGSTROM).tolist(),
        angular_cap=LMAX,
        cutoff_Ha=CUTOFF_HA,
    )
    return source


def _baseline(ions, hosts):
    """Check the two shared corners against the independent pre-factorial run."""
    frozen = json.loads(Path(__file__).with_name("ce_refine.json").read_text())
    fine = str(RADIAL[-1])
    if any(ions[fine][k] != frozen["ion"][k] for k in ("reference", "lines")):
        raise ArithmeticError("changed relativistic endpoint")
    errors = {}
    for b in ORBITALS:
        before = frozen["results"][b]["B_dir"]
        now = hosts[b]["results"][AUXILIARIES[0]]
        for key in ("gas", "cluster"):
            if (
                now["references"][key]["basis_sha256"]
                != before["environment"][key]["basis_sha256"]
            ):
                raise ArithmeticError("changed scalar basis")
        errors[b] = {}
        for item, limit in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
            delta = np.max(
                abs(
                    np.array(now["predictions"][fine][item])
                    - before["mean_field"][item]
                )
            )
            if not delta < limit:
                raise ArithmeticError("host endpoint changed")
            errors[b][item] = float(delta)
    return errors


def run(db):
    """One full factorial run, including atomic and embedded ground states."""
    source = provenance()
    if len(source["affinity"]) != 2 or any(
        t != "1" for t in source["threads"].values()
    ):
        raise RuntimeError("pin two cores with one thread per library")
    start = perf_counter()
    cpu = os.times()
    load = [os.getloadavg()[0]]
    ions = {}
    matrices = {}
    # Separate pools to release the memory used by atomic polarization
    # before PySCF assesses the remaining in-memory density-fitting budget.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        tasks = {
            str(n): pool.submit(ce_ion.solve, n, LMAX, CUTOFF_HA)
            for n in reversed(RADIAL)
        }
        for key, job in tasks.items():
            orbs, bsp, diag, ions[key] = job.result()
            matrices[key] = (orbs, bsp, diag)
            print("Ce IV", key, ions[key]["timing"]["wall_s"], flush=True)
    t1 = perf_counter()
    load.append(os.getloadavg()[0])
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        jobs = {b: pool.submit(_host, b, matrices) for b in ORBITALS}
        hosts = {b: job.result() for b, job in jobs.items()}
    changes = contrasts(hosts)
    errors = _baseline(ions, hosts)
    for ns, ion in ions.items():
        obs = ce_vertex.score(ion, db)
        for host in hosts.values():
            for row in host["results"].values():
                pred = row["predictions"][ns]
                pred.update(transfer._score_pair(pred["bands_cm1"], obs))
    end = os.times()
    load.append(os.getloadavg()[0])
    timing = dict(
        wall_s=perf_counter() - start,
        atomic_stage_s=t1 - start,
        cpu_with_children_s=sum(end[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        max_child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    if source != provenance():
        raise RuntimeError("source changed during measurement")
    return dict(
        source=source,
        ions=ions,
        hosts=hosts,
        contrasts=changes,
        baseline_max_difference=errors,
        timing=timing,
    )


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
