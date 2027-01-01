"""Differential embedding of the Ce IV 4f/5d attachment space in YAG.

See ce_host.md for reference, boundary, projection and response conventions.
No absorption energies enter the embedding.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import BOHR_RADIUS_M, HARTREE_CM1
from docs.branch_physics import ce, ce_ion, ce_yag, transfer

ANGSTROM = 1e10 * BOHR_RADIUS_M
# George et al., Chem. Mater. 25 (2013), Table 2, doi:10.1021/cm401598n.
# 295 K, Y2.91Ce0.09Al5O12. Preserve Ia-3d directions, change only radii.
SHELLS = (
    ("O", 4, 2.40),
    ("O", 4, 2.50),
    ("Al", 2, 3.05),
    ("Al", 4, 3.41),
    ("Al", 4, 3.71),
    ("Y", 4, 3.71),
)
CORES = {"Al": "stuttgart rlc", "Y": "crenbs"}


def geometry(relax):
    host = json.loads(Path(ce.__file__).with_name("ce_lines.json").read_text())["yag"]
    cell, sites, charges, original = ce_yag.host(host)
    if not (np.all(charges[:64] == 3) and np.all(charges[64:] == -2)):
        raise ValueError("expected the 24 Y and 40 Al sites first")
    unused = {"O": original, "Al": sites[24:64], "Y": sites[:24]}
    old, new, atoms = [], [], []
    for symbol, count, radius in SHELLS:
        xyz = unused[symbol]
        r = np.linalg.norm(xyz, axis=1)
        pick = np.flatnonzero((r > 0) & (abs(r - min(r[r > 0])) < 1e-9))
        if len(pick) != count:
            raise ValueError("incomplete YAG coordination shell")
        old.extend(xyz[pick])
        new.extend(
            xyz[pick] * (radius / ANGSTROM / r[pick, None]) if relax else xyz[pick]
        )
        atoms.extend([symbol] * count)
        unused[symbol] = np.delete(xyz, pick, axis=0)
    return cell, sites, charges, np.array(old), np.array(new), atoms


def cation_field(mol, atoms, old, new):
    """Replace the 14 local +3 monopoles by displaced large-core potentials.

    Only finite differences of point potentials and short-range ECP integrals.
    There are no AO, occupied orbital or polarization degrees on the cations.
    """
    from pyscf import gto

    if (
        len(atoms) != 14
        or old.shape != (14, 3)
        or new.shape != (14, 3)
        or atoms.count("Y") != 4
        or atoms.count("Al") != 10
    ):
        raise ValueError("expected the full Al10 Y4 shell")
    # Auxiliary s functions satisfy the molecule builder. No integral has one
    # of them as bra or ket. Restrict both AO indices to the inner molecule.
    ions = gto.M(
        atom=list(zip(atoms, new, strict=True)),
        unit="Bohr",
        verbose=0,
        basis={atom: [[0, [1.0, 1.0]]] for atom in CORES},
        ecp=CORES,
        charge=3 * len(atoms),
    )
    if not np.all(ions.atom_charges() == 3):
        raise ValueError("boundary cores must leave three valence charges")
    full = mol + ions
    correction = full.intor("ECPscalar", hermi=1, shls_slice=(0, mol.nbas, 0, mol.nbas))
    correction -= mol.intor("ECPscalar", hermi=1)
    if not np.array_equal(old, new):
        v = mol.intor("int1e_grids", hermi=1, grids=np.vstack([old, new]))
        correction += 3 * (v[: len(old)] - v[len(old) :]).sum(axis=0)
    return correction


def dress(mf, active):
    """Canonical orthogonalization of a maximum-weight invariant subspace.

    The selected set maximizes the summed projection into the Pauli-allowed
    atomic space among equal-sized sets of canonical virtual orbitals. The
    polar factor then fixes the unique closest frame. Do not split a tied
    or degenerate shell at the selection boundary.
    """
    from scipy.linalg import polar

    empty = mf.mo_occ == 0
    v = mf.mo_coeff[:, empty]
    eps = mf.mo_energy[empty]
    if not mf.converged or np.iscomplexobj(active) or active.ndim != 2:
        raise ValueError("expected a converged real reference and active frame")
    overlap = v.T @ mf.get_ovlp() @ active
    if not np.allclose(overlap.T @ overlap, np.eye(active.shape[1]), rtol=0, atol=1e-8):
        raise ValueError("expected an orthonormal active frame in the virtual space")
    weight = np.sum(overlap**2, axis=1)
    n = active.shape[1]
    rank = np.argsort(-weight)
    chosen, rest = rank[:n], rank[n:]
    if len(rest) and (
        weight[chosen[-1]] - weight[rest[0]] < 1e-8
        or np.min(abs(eps[chosen, None] - eps[rest])) < 1e-8
    ):
        raise ValueError("ambiguous virtual shell boundary")
    rotation, gram = polar(overlap[chosen])
    values = np.linalg.eigvalsh(gram)
    if values[0] <= 1e-8:
        raise ValueError("rank deficient virtual projection")
    frame = v[:, chosen] @ rotation
    f = mf.get_fock()
    error = np.linalg.norm(f @ frame - mf.get_ovlp() @ frame @ (frame.T @ f @ frame))
    if not error < 1e-6:
        raise ArithmeticError("hybridized space is not invariant")
    return frame, dict(
        invariant_residual_Ha=error,
        virtual_indices=chosen.tolist(),
        weights=weight[chosen].tolist(),
        largest_discarded_weight=float(max(weight[rest], default=0.0)),
        min_overlap2=float(values[0] ** 2),
    )


def environment(relax, cores, basis):
    from scipy.spatial.distance import cdist

    from docs.branch_physics import ce_environment as env

    cell, sites, charges, old, new, atoms = geometry(relax)
    boundary = potential = None
    t0 = perf_counter()
    if cores:
        mol = env.molecule(new[:8], oxygen_basis=basis)
        boundary = cation_field(mol, atoms[8:], old[8:], new[8:])
        xyz = mol.atom_coords()
        potential = 3 * (1 / cdist(xyz, new[8:]) - 1 / cdist(xyz, old[8:])).sum(axis=1)
    elif relax:
        raise ValueError("displaced cations require the explicit boundary")
    wall = perf_counter() - t0
    gas, cluster, report = env.solve(
        cell,
        sites,
        charges,
        new[:8],
        original_cage=old[:8],
        boundary=boundary,
        boundary_sites=potential,
        oxygen_basis=basis,
    )
    report.update(
        outer_cores=CORES if cores else None, structure="EXAFS" if relax else "host"
    )
    report["wall_s"]["boundary"] = wall
    return gas, cluster, report


def _summary(op):
    """Scalar block centroids and the f-d mixing norm in cm^-1."""
    f = float(np.diag(op)[:7].mean() * HARTREE_CM1)
    d = float(np.diag(op)[7:].mean() * HARTREE_CM1)
    return dict(
        f=f, d=d, difference=d - f, mixing=np.linalg.norm(op[:7, 7:]) * HARTREE_CM1
    )


def _embedding(gas, cluster, atom, bath, dynamic, diagnose):
    from docs.branch_physics import ce_dynamic, ce_response
    from docs.branch_physics import ce_project as proj

    orbs, bsp, diag = atom
    cg, cc, parts, project = proj.project(gas, cluster)
    project["overlaps"] = proj.radial_overlap(gas, cg, orbs, bsp)
    active, hybrid = dress(cluster, cc)
    fc = cluster.get_fock()
    frozen = sum(parts.values())
    parts["hybridization"] = active.T @ fc @ active - cc.T @ fc @ cc
    field = frozen + parts["hybridization"]
    ga, gc, gx, gr = ce_response.terms(gas, cg)
    ca, full, sex, cr = ce_response.terms(cluster, active, bath=bath)
    shifts = dict(coh=full - gc, delta_sex=sex - gx, restricted_coh=ca - ga)
    routes = dict(
        mean_field=field,
        restricted=field + ca - ga,
        cohsex=field + full - gc + sex - gx,
    )
    response = dict(gas=gr, cluster=cr)
    sensitivity = {}
    if diagnose:
        # Failure diagnosis only at the registered benchmark. Never replace
        # a prediction by the result of deleting particle-hole channels.
        a, response["gas_sensitivity"] = ce_response.sensitivity(gas, cg)
        b, response["cluster_sensitivity"] = ce_response.sensitivity(
            cluster, active, bath=bath
        )
        sensitivity = {k: field + b[k] - a[k] for k in a}
    if bath is not None:
        shifts["outer"] = np.asarray(cr.pop("bath_only_Ha"))
        routes["outer"] = field + shifts["outer"]
    if dynamic:
        if bath is not None:
            raise ValueError("full modes with a classical bath are unsupported")
        a, response["gas_modes"] = ce_dynamic.onshell(gas, cg)
        b, response["cluster_modes"] = ce_dynamic.onshell(cluster, active)
        shifts["dynamic"] = b - a
        routes["dynamic"] = field + b - a

    def bands(op, frame):
        h = np.diag(diag) + proj.lift(op, orbs, bsp)
        e, v = np.linalg.eigh(h)
        if not np.allclose(e[1::2], e[::2], atol=1e-11, rtol=0):
            raise ArithmeticError("broken time-reversal pairs")
        d = np.sum(abs(v[14:]) ** 2, axis=0)
        if max(d[:14]) >= 0.5 or min(d[14:]) <= 0.5:
            return dict(status="interleaved", d_weights=d[::2].tolist())
        return dict(
            bands_cm1=((e[14::2] - e[0]) * HARTREE_CM1).tolist(),
            min_d_weight=float(min(d[14:])),
            oscillator_strength=proj.dipole_strength(cluster, frame, orbs, bsp, h),
        )

    results = {"projected": bands(frozen, cc)}
    results.update({k: bands(x, active) for k, x in routes.items()})
    return dict(
        projection=project,
        hybridization=hybrid,
        response=response,
        increments_cm1={k: _summary(v) for k, v in {**parts, **shifts}.items()},
        sensitivity_only={k: bands(x, active) for k, x in sensitivity.items()},
        routes=results,
    )


def evaluate(
    db,
    *,
    basis="def2-svp",
    relax=True,
    cores=True,
    radius=0.75,
    dynamic=False,
    diagnose=False,
    refine_ion=False,
):
    """Rebuild the two references and score only after predicting all five bands."""
    from docs.branch_physics import ce_bath

    if radius is not None and (not cores or not 0.5 <= radius <= 1.0):
        raise ValueError(
            "polarizable exterior requires complete local cation boundary and 0.5–1 cell"
        )
    if dynamic and (basis != "6-31g" or radius is not None):
        raise ValueError("all-mode control requires 6-31g and no classical bath")
    load = os.getloadavg()[0]
    start, cpu = perf_counter(), process_time()
    params = (100, 20, 3200.0) if refine_ion else (50, 16, 800.0)
    orbs, bsp, diag, ion = ce_ion.solve(*params)
    t1 = perf_counter()
    gas, cluster, report = environment(relax, cores, basis)
    bath = None
    if radius is not None:
        cluster, bath, report["bath"] = ce_bath.polarize(
            cluster, geometry(relax), radius
        )
    t2 = perf_counter()
    row = _embedding(gas, cluster, (orbs, bsp, diag), bath, dynamic, diagnose)
    obs = transfer.observations(db)
    for key, line in ion["lines"].items():
        if abs(1e7 / line["measured_nm"] - obs["asd-ce-3-" + key]) > 1e-8:
            raise ValueError("gas reference differs from the registered line")
    for record in row["routes"].values():
        if "bands_cm1" in record:
            record.update(transfer._score_pair(record["bands_cm1"], obs))
    row.update(
        ion_parameters=params,
        gas_reference=ion["reference"],
        lines=ion["lines"],
        environment=report,
    )
    row["timing"] = dict(
        load=[load, os.getloadavg()[0]],
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        gas_s=t1 - start,
        environment_s=t2 - t1,
        process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return row


def provenance():
    from pyscf import gto

    source = transfer.provenance()
    root = Path(__file__).resolve().parents[2]
    source["baseline"] = "cf0f7d9eac95de199f700047cbd4d49eb8373c3e"
    source["geometry"] = dict(
        doi="10.1021/cm401598n",
        table=2,
        temperature_K=295,
        specimen="Y2.91Ce0.09Al5O12",
        shells_A=SHELLS,
    )
    source["boundary_sha256"] = hashlib.sha256(
        json.dumps(
            {a: gto.basis.load_ecp(e, a) for a, e in CORES.items()}, sort_keys=True
        ).encode()
    ).hexdigest()
    for name in ("environment", "project", "host", "bath", "response", "dynamic"):
        path = Path(__file__).resolve().with_name("ce_" + name + ".py")
        source["sha256"][str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return source


def run(db):
    """Two independent rebuilds and one-axis controls. No fit or line shifts."""
    source = provenance()
    results = {}
    cases = [
        ("svp", dict(diagnose=True)),
        ("host_points", dict(relax=False, cores=False, radius=None)),
        ("host_cores", dict(relax=False, radius=None)),
        ("local", dict(radius=None)),
        ("svp_repeat", dict(diagnose=True)),
        ("radius_half", dict(radius=0.5)),
        ("radius_one", dict(radius=1.0)),
        ("small", dict(basis="6-31g")),
        ("dynamic_local", dict(basis="6-31g", radius=None, dynamic=True)),
        ("tzvp", dict(basis="def2-tzvp")),
        ("fine_ion", dict(refine_ion=True)),
    ]
    for key, options in cases:
        row = evaluate(db, **options)
        print(
            key,
            row["timing"],
            {k: v.get("bands_cm1", [])[:2] for k, v in row["routes"].items()},
            flush=True,
        )
        results[key] = row
        if not options.get("refine_ion") and (
            row["gas_reference"] != results["svp"]["gas_reference"]
            or row["lines"] != results["svp"]["lines"]
        ):
            raise ArithmeticError("changed gas baseline")
    if results["svp"]["routes"] != results["svp_repeat"]["routes"]:
        raise ArithmeticError("non-reproducible embedding")
    if provenance() != source:
        raise RuntimeError("source changed during run")
    return dict(
        source=source,
        results=results,
        load_ok=max(max(x["timing"]["load"]) for x in results.values()) < 16,
    )


if __name__ == "__main__":
    import sys

    report = run(sys.argv[1])
    with Path(sys.argv[2]).open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
