"""Periodic CHGNet endpoints -> CeO8 counterpoise spectra in the 132-spline frame.

Preserve the parent 32 exterior oxygen and 160 dipole site/image lists through
relaxation, including crossings of radial cutoffs. Reuse the unperturbed frozen
spherical ion template. Ewald sites, local cation cores, outer projector, bath,
AO and ghost centers all use the same displaced Cartesian positions.
"""

from __future__ import annotations

import hashlib
import json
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

from docs.branch_physics import (
    ce_aimp,
    ce_bath,
    ce_environment,
    ce_field_fast,
    ce_ground,
    ce_highfield,
    ce_host,
    ce_interion,
    ce_joint,
    ce_lanes,
    ce_outer,
    ce_oxygen,
    ce_quickfield,
    ce_shells,
    ce_strain,
    ce_structure,
    ce_tile_ghost,
    ce_valence,
    ce_yag,
)
from docs.branch_physics import ce_defect_relax as relax


def move(points, base, relaxed, cell):
    """Find (site, image) before displacement. Never rematch after it."""
    d = points[:, None, :] - base
    shift = np.rint(d / cell)
    distances = np.linalg.norm(d - cell * shift, axis=2)
    if not np.all((distances < 1e-9).sum(axis=1) == 1):
        raise ValueError("ambiguous periodic image")
    ids = distances.argmin(axis=1)
    return relaxed[ids] + cell * shift[np.arange(len(ids)), ids]


def embedding(case, row):
    key = case["key"]
    x = relax.validate(row, case)
    original, meta, f, _, normal, count = relax.setup(key)
    cell, sites, q, old = original[:4]
    inv = np.linalg.inv(f)
    # Positions are stored in Å along Cartesian axes. The Ewald routine
    # applies F exactly once, so undo F for the periodic reference chart.
    unwrapped = (x - x[case["center"]]) @ inv.T / ce_host.ANGSTROM
    delta = unwrapped - sites
    delta -= np.rint(delta / cell) * cell
    if np.max(np.linalg.norm(delta, axis=1)) > cell / 4:
        raise ValueError("site displacement exceeds image budget")
    relaxed = sites + delta
    inner = relaxed[case["region"]]
    atoms = [case["symbols"][i] for i in case["region"]]
    if (
        atoms[:8] != ["O"] * 8
        or atoms[8:].count("Y") != 4
        or atoms[8:].count("Al") != 10
    ):
        raise ValueError("changed cation or oxygen shell")
    # Move both reference and actual formal sites. No additional radial
    # correction to a monopole already at the relaxed coordinate.
    shape = (cell, relaxed, q, inner, inner, atoms)

    def transport(points):
        return move(points, sites[64:], relaxed[64:], cell) @ f.T

    bath = transport(ce_bath._centers(cell, sites, q, old[:8], 0.75))
    frozen = transport(ce_aimp.centers(original, 32))
    xyz = inner @ f.T
    if not (
        len(bath) == 160
        and np.min(cdist(bath, xyz[:8])) > 1
        and np.all((cdist(frozen, bath) < 1e-9).sum(axis=1) == 1)
    ):
        raise ArithmeticError("inconsistent exterior images")
    radii = np.linalg.norm(xyz[:8], axis=1) * ce_host.ANGSTROM
    if min(np.linalg.norm(bath, axis=1)) * ce_host.ANGSTROM <= max(radii):
        raise ArithmeticError("migrating first-shell oxygen")
    r0, b = ce_valence.PARAM["Ce3"]
    # Nonaffine displacements in the actual Cartesian frame.
    u = (delta @ f.T) * ce_host.ANGSTROM
    info = dict(
        geometry=meta["geometry"],
        key=key,
        normal=normal,
        multiplicity=count,
        Ce_O_A=radii.tolist(),
        Ce_bond_valence=float(np.exp((r0 - radii) / b).sum()),
        max_displacement_A=float(np.linalg.norm(u, axis=1).max()),
        max_force_eV_A=float(np.linalg.norm(row["forces_eV_A"], axis=1).max()),
        cation_order=atoms[8:],
        coords_sha256=hashlib.sha256(
            np.vstack((relaxed @ f.T, xyz, frozen, bath)).tobytes()
        ).hexdigest(),
    )
    return SimpleNamespace(
        original=original,
        shape=shape,
        f=f,
        xyz=xyz,
        bath=bath,
        frozen=frozen,
        d2=key in relax.D2_CASES,
        info=info,
    )


def polarize(mol, e):
    """Use the relaxed formal crystal as reference for the same dipole bath."""
    cell = e.shape[0]
    eps = ce_yag.EPS_ELECTRONIC
    alpha = 3 * cell**3 * np.linalg.det(e.f) / (4 * np.pi * 96) * (eps - 1) / (eps + 2)
    a = ce_bath._dipoles(e.bath, alpha)
    # The 14 local +3 cations cancel in the response source. Both Ce and
    # all eight QM oxygen nuclei must replace their formal charges.
    const = ce_bath._sources(
        e.bath, mol.atom_coords(), mol.atom_charges() - np.r_[3.0, np.full(8, -2.0)]
    )
    l = cholesky(a, lower=True)
    field = ce_bath._fields(mol, e.bath)
    return SimpleNamespace(
        a=a,
        const=const,
        field=field,
        u=solve_triangular(l, const, lower=True),
        bath=solve_triangular(l, field, lower=True),
    )


def triangular(m, o, p, points, pool):
    """Exact C1 J,K. Reverse ordered intersite pairs by transposition."""
    from pyscf.scf import jk

    n = len(points)
    ns, na = o.nbas // n, o.nao // n
    if not (
        np.array_equal(points, o.atom_coords())
        and np.array_equal(
            o.aoslice_by_atom(),
            [[i * ns, (i + 1) * ns, i * na, (i + 1) * na] for i in range(n)],
        )
        and p.shape == (o.nao, o.nao)
        and np.isrealobj(p)
        and np.linalg.norm(p - p.T) < 1e-11
    ):
        raise ValueError("require symmetric one-spin density and identical O shells")
    tasks = []
    for i in range(n):
        tasks.append((i, i, i + 1, 1))
        for a in range(i + 1, n, 8):
            tasks.append((i, a, min(n, a + 8), 2))
    if sum((b - a) * w for _, a, b, w in tasks) != n * n:
        raise ArithmeticError("missing pair")
    tasks.sort(key=lambda z: z[1] - z[2])

    def one(task):
        i, a, b, w = task
        sl = (i * ns, (i + 1) * ns, a * ns, b * ns)
        dm = p[i * na : (i + 1) * na, a * na : b * na]
        j = jk.get_jk(
            (o, o, m, m),
            dm.T.copy(),
            scripts="ijkl,ji->kl",
            aosym="s2kl",
            hermi=1,
            shls_slice=(*sl, 0, m.nbas, 0, m.nbas),
        )
        k = jk.get_jk(
            (m, o, o, m),
            dm.copy(),
            scripts="ijkl,jk->il",
            shls_slice=(0, m.nbas, *sl, 0, m.nbas),
        )
        return w * np.stack((2 * j, -k))

    v = sum(pool.map(one, tasks))
    return 0.5 * (v + v.transpose(0, 2, 1)), len(tasks)


def exterior(m, e, pool):
    from pyscf import gto

    t = perf_counter()
    points = e.frozen
    o, p, b, _, info = ce_interion.exterior(e.original, "cc-pvdz", points)
    overlap = gto.intor_cross("int1e_ovlp", m, o)
    mono = m.intor("int1e_grids", hermi=1, grids=points).sum(axis=0)
    nuclear = 10 * np.sum(1 / cdist(m.atom_coords(), points), axis=1)
    for i, x in enumerate(m.atom_coords()):
        with o.with_rinv_origin(x):
            nuclear[i] -= 2 * np.einsum("ij,ij", o.intor_symmetric("int1e_rinv"), p)
    enuc = float(m.atom_charges() @ nuclear)
    start = perf_counter()
    if e.d2:
        (j, k), jobs = ce_lanes.direct(m, o, p, points, 4)
    else:
        (j, k), jobs = triangular(m, o, p, points, pool)
    op = j - 10 * mono + k + overlap @ b @ overlap.T
    if not (np.linalg.norm(op - op.T) < 1e-9 and np.linalg.eigvalsh(k)[-1] < 1e-9):
        raise ArithmeticError("exchange or symmetry failure")
    info.update(
        chunks=jobs,
        direct_s=perf_counter() - start,
        wall_s=perf_counter() - t,
        nuclear_Ha=enuc,
        total_operator_sha256=hashlib.sha256(op.tobytes()).hexdigest(),
    )
    return 0.5 * (op + op.T), enuc, info


def solve(e, pool):
    from pyscf import df, gto

    t = perf_counter()
    basis = ce_strain.BASIS
    m = ce_environment.molecule(e.xyz[:8], oxygen_basis=basis)
    m.max_memory = 10500
    host = ce_ground._reference(m)
    host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O": ce_outer.AUX}
    size = ce_highfield.budget(
        m.nao, df.addons.make_auxmol(m, host.with_df.auxbasis).nao, 480
    )
    if size > 10 * 1024**3:
        raise MemoryError("baseline DF budget exceeded")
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
    seed = ce_environment._ionic_guess(gas, m, basis)
    v, en, audit = exterior(m, e, pool)
    print("outer", audit["wall_s"], flush=True)
    hjob = pool.submit(ce_strain.core, m.copy(), e.shape, e.f, None, e.d2)
    bjob = pool.submit(polarize, m.copy(), e)
    pending = pool.submit(guest.get_hcore)
    host.with_df.build()
    ce_tile_ghost._same_functions(host.with_df.auxmol, guest.with_df.auxmol)
    host.with_df._cderi.flags.writeable = False
    guest.with_df._cderi = host.with_df._cderi
    if e.d2:
        op = ce_field_fast.Factors(host, ce_ground._basis(m), pool)
        close = ce_quickfield.close
        ghost, gr = ce_lanes.solve_ghost(
            guest, ce_oxygen._bare(gas, guest), op, pending
        )
    else:
        op = ce_strain.Full(host, pool)
        close = ce_highfield._scf
        core = pending.result()
        guest.get_hcore = lambda *args: core
        ghost, gr = close(guest, ce_oxygen._bare(gas, guest), op)
    h, enuc = hjob.result()
    env = bjob.result()
    env.h, env.nuc = h + v, enuc + en
    prep = perf_counter() - t
    print("through ghost", prep, flush=True)
    ref, hr = close(host, seed, op, env=env)
    return (
        gas,
        ref,
        ghost,
        dict(
            gas=ga,
            host=hr,
            ghost=gr,
            d2=e.d2,
            exterior=audit,
            workspace_bytes=size,
            through_ghost_s=prep,
        ),
    )


def identity():
    s = ce_strain.identity()
    for file in (
        __file__,
        ce_strain.__file__,
        relax.__file__,
        ce_valence.__file__,
        ce_lanes.__file__,
        relax.PARENT,
        Path(ce_strain.__file__).with_suffix(".json"),
    ):
        path = Path(file).resolve()
        s["sha256"][str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    s.update(baseline=relax.BASE)
    return s


def sample(gas_folder, folder, key):
    source = identity()
    if len(source["affinity"]) != 4 or set(source["threads"].values()) != {"1"}:
        raise ValueError("pin four CPUs, one thread per kernel")
    start, cpu, load = perf_counter(), sum(os.times()[:4]), os.getloadavg()[0]
    path = folder / "cells" / f"{key}.json"
    structure = json.loads(path.read_bytes())
    provenance = structure["source"]
    raw = folder / "input.json"
    if not (
        provenance["input_sha256"] == ce_structure.sha(raw)
        and provenance["sha256"] == ce_structure.sha(relax.__file__)
        and provenance["weights_sha256"]
        == json.loads(relax.PARENT.read_bytes())["source"]["weights_sha256"]
        and json.loads(raw.read_bytes()) == json.loads(json.dumps(relax.prepare()))
    ):
        raise ValueError("changed cell or force model")
    case = relax.inputs(key)
    e = embedding(case, structure)
    atom, ion = ce_outer.restore(gas_folder)
    with ThreadPoolExecutor(max_workers=4) as pool:
        gas, host, ghost, audit = solve(e, pool)
    row, frame = ce_shells.optical(gas, host, ghost, atom)
    ce_strain.polarized(atom, host.mol, row, frame["host"], case["normal"])
    if source != identity():
        raise ValueError("source changed")
    return dict(
        key=key,
        structure=e.info,
        ground=audit,
        source=source,
        structure_sha256=ce_structure.sha(path),
        radial_sha=ce_structure.sha(gas_folder / "radial.npz"),
        ion_reference=ion["reference"],
        basis=ce_strain.BASIS,
        aux=ce_outer.AUX,
        **row,
        wall_excluding_structure_and_gas_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu,
        load=[load, os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    gas, directory, key = sys.argv[1:]
    result = sample(Path(gas), Path(directory), key)
    print(
        key,
        result["bands"]["bands_cm1"][:2],
        result["wall_excluding_structure_and_gas_s"],
    )
    ce_structure.dump(Path(directory) / f"{key}.json", result)
