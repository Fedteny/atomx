"""Periodic geometry and formal-charge shells for the local optical calculation."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import ce_compensation as defect
from docs.branch_physics import ce_environment as env
from docs.branch_physics import ce_host, ce_joint, ce_project, ce_structure

FILE = Path(ce_structure.__file__).with_suffix(".json")
COORDINATIONS = ("octahedral", "tetrahedral")


def lattice(data, case):
    """Track each original atom through relaxation, keeping its lattice image."""
    initial = data["initial"]
    if initial != ce_structure.inputs() or data["source"][
        "source_sha256"
    ] != ce_structure.sha(ce_structure.__file__):
        raise ValueError("different YAG geometry source")
    row = data["structures"][case]
    if row["symbols"] != ce_structure.species(initial, case):
        raise ValueError("mismatched atomic species")
    pos, force = [np.asarray(row[k], float) for k in ("positions_A", "forces_eV_A")]
    cell = initial["cell_A"]
    if not (
        pos.shape == force.shape == (160, 3)
        and np.isfinite(pos).all()
        and np.linalg.norm(force, axis=1).max() < ce_structure.FMAX
        and row["final_eV"] <= row["initial_eV"]
    ):
        raise ValueError("nonstationary or invalid cell")
    center, region = initial["centre"], np.asarray(initial["region"])
    shift = pos - pos[center]
    delta = shift - np.asarray(initial["positions_A"])
    delta -= cell * np.rint(delta / cell)
    if np.max(np.linalg.norm(delta, axis=1)) >= cell / 4:
        raise ValueError("site assignment ambiguous")
    sites = np.asarray(initial["positions_A"]) + delta
    ions = sites[region]
    radii = np.linalg.norm(ions[:8], axis=1)
    info = dict(
        case=case,
        Ce_O_A=radii.tolist(),
        Ce_O_mean_A=float(radii.mean()),
        max_force_eV_A=float(np.linalg.norm(force, axis=1).max()),
    )
    charges = np.array([3.0] * 64 + [-2.0] * 96)
    if case in COORDINATIONS:
        index = defect.site(ce_host.geometry(False), case)[0]
        mg = region[index]
        if row["symbols"][mg] != "Mg":
            raise ValueError("wrong Mg image")
        charges[center] += 1
        charges[mg] -= 1
        d = sites[64:] - sites[mg]
        distance = np.linalg.norm(d - cell * np.rint(d / cell), axis=1)
        first = np.sort(distance[distance < 2.5])
        if len(first) != {"octahedral": 6, "tetrahedral": 4}[case]:
            raise ValueError("Mg changed coordination")
        info.update(
            site_index=index,
            Mg_O_A=first.tolist(),
            Ce_Mg_A=float(np.linalg.norm(ions[index])),
        )
    a = ce_host.ANGSTROM
    return (
        cell / a,
        sites / a,
        charges,
        ions / a,
        ions / a,
        ce_host.geometry(False)[5],
    ), info


def solve(case, *, constrained=False, oxygen_basis="def2-svp"):
    """Periodic monopoles including replicas. Only the central defect polarizes.

    The static bath is the incremental response around a background with the
    same relaxed positions and formal replicas but central Y and Al restored.
    The central substitutions and the quantum electron density are its sources.
    """
    if case not in COORDINATIONS:
        raise ValueError("require a compensated environment")
    start = perf_counter()
    if oxygen_basis not in ce_joint.ORBITALS:
        raise ValueError("unsupported oxygen space")
    if constrained:
        from docs.branch_physics import ce_valence

        source = Path(ce_valence.__file__).with_suffix(".json")
        data = ce_valence.checked(json.loads(source.read_bytes()))
    else:
        data = json.loads(FILE.read_bytes())
    shape, info = lattice(data, case)
    info["oxygen_basis"] = oxygen_basis
    info["constraint"] = "bond-valence sums" if constrained else "none"
    if constrained:
        info["max_tangent_force_eV_A"] = info.pop("max_force_eV_A")
    index = info["site_index"]
    inner, mol, cores = defect.region(shape, index, "Mg", oxygen_basis)
    cell, sites, q, old, _, _ = shape
    lattice_field = ewald(
        [cell] * 3, sites, q, np.vstack((np.zeros(3), old)), *env._EWALD
    )
    removed = lattice_field.charges[lattice_field.omit]
    if (
        len(removed) != 23
        or removed.sum() != 29
        or mol.charge + cores.charge != 29
        or np.count_nonzero(removed == 4) != 1
        or np.count_nonzero(removed == 2) != 1
    ):
        raise ValueError("missing periodic compensation")
    ext, point = defect._core(mol, cores)
    potential = lattice_field.potential_matrix(mol) - ext
    nuclei = lattice_field.at(mol.atom_coords()) + point
    gas, _ = env._reference(env.molecule(None))
    dm = np.pad(
        env._ionic_guess(gas, inner, oxygen_basis), ((0, mol.nao - inner.nao),) * 2
    )
    ref, _ = env._reference(mol, potential=potential, sites=nuclei, dm0=dm)
    aux = ce_joint.AUXILIARIES[1]
    gas, ref = (ce_joint._reference(m, aux) for m in (gas, ref))
    mf, bath, polar = defect._stationary(ref, cores, shape, 0.75)
    _, cc, _, projection = ce_project.project(gas, mf)
    active, dress = ce_host.dress(mf, cc)
    info.update(
        stationary=ce_joint._audit(mf, aux),
        gas=ce_joint._audit(gas, aux),
        ewald_omitted=len(removed),
        ewald=env._EWALD,
        defect_charge=0,
        projection=projection,
        hybridization=dress,
        bath=polar,
        wall_s=perf_counter() - start,
    )
    return mf, active, bath, info
