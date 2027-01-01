"""Replace the single-ion spectral exchange by its four-center integral.

Hold the oxygen density, penalty, penetration, Madelung potential, response
bath and both cluster bases fixed within each comparison. No density or
orbital from one of the tested host solutions initializes another.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_aimp,
    ce_environment,
    ce_field_fast,
    ce_grid128,
    ce_ground,
    ce_host,
    ce_outer,
    ce_precision,
    ce_shells,
    ce_structure,
    ce_survey,
)


def contract(basis, primitive, d):
    """Recover the exact one-spin contracted s,p density of the spherical ion."""
    from pyscf import gto

    atom = gto.M(atom="O 0 0 0", charge=-2, basis=basis, verbose=0)
    p, t = atom.decontract_basis(aggregate=True)
    if p._basis != primitive._basis:
        raise ValueError("unmatched primitive expansion")
    n = sum(atom.bas_angular(i) < 2 for i in range(atom.nbas))
    if not all(atom.bas_angular(i) < 2 for i in range(n)):
        raise ValueError("require ordered sp shells")
    t = t[:, : atom.ao_loc_nr()[n]]
    u = np.linalg.pinv(t)
    dm = u @ (d * 0.5) @ u.T
    if not np.linalg.norm(t @ dm @ t.T * 2 - d) < 1e-12:
        raise ArithmeticError("incomplete frozen-ion density")
    return atom, dm, n


def cross(m, ion, pt):
    """Complete positive K on the cluster AO space at one exterior oxygen."""
    from pyscf.scf import jk

    o, d, n = ion
    b = o.set_geom_(pt[None], unit="Bohr", inplace=False)
    return jk.get_jk(
        (m, b, b, m),
        d,
        scripts="ijkl,jk->il",
        shls_slice=(0, m.nbas, 0, n, 0, n, 0, m.nbas),
    )


def replace(m, shape, basis, pool):
    start = perf_counter()
    ops, enuc, audit = ce_aimp.terms(m, shape, basis, 32)
    p, d, _, _, repeated = ce_aimp.ion(shape, basis)
    if repeated["orbital_Ha"] != audit["orbital_Ha"]:
        raise ArithmeticError("different oxygen solutions")
    ion = contract(basis, p, d)
    points = ce_aimp.centers(shape, 32)
    ids, mult = ce_ground._orbits(points)
    k = sum(
        w * r
        for w, r in zip(
            mult, pool.map(lambda pt: cross(m, ion, pt), points[ids]), strict=True
        )
    )
    c, sc, g = ce_ground._basis(m)
    a = c.T @ k @ c
    a[g[:, None] != g] = 0
    if not np.linalg.norm(a - a.T) < 1e-10:
        raise ArithmeticError("non-Hermitian exchange")
    a = (a + a.T) * 0.5
    if not np.linalg.eigvalsh(a)[0] > -1e-10:
        raise ArithmeticError("indefinite exchange")
    old = ops[1].copy()
    ops[1] = -sc @ a @ sc.T
    audit["spectral_norms"] = audit.pop("frobenius_orthonormal_Ha")
    audit.update(
        exchange="four-center K",
        difference_K=float(np.linalg.norm(c.T @ (ops[1] - old) @ c)),
        through_exact_s=perf_counter() - start,
    )
    return ops, enuc, audit


CASES = (1, *range(6, 13))


def run(db, folder, index):
    if index not in CASES:
        raise ValueError("unregistered four-center case")
    name, basis, specs = ce_outer.model(index)
    control_indices = (1, 4, 5) if index == 1 else (0,)
    path = Path(__file__).resolve()
    digest = ce_structure.sha(path)
    source = ce_outer.fingerprint()
    if len(source["affinity"]) != 3 or set(source["threads"].values()) != {"1"}:
        raise ValueError("pin three resources")
    atom, ion = ce_outer.restore(folder)
    controls = folder / f"row{index}.json"
    original = ce_structure.sha(controls)
    ctrl = json.loads(controls.read_bytes())
    if (
        ctrl["index"] != index
        or ctrl["basis"] != basis
        or ctrl["structure"]["geometry"] != name
        or ctrl["radial_sha256"] != ce_structure.sha(folder / "radial.npz")
    ):
        raise ValueError("changed geometry, orbitals or radial source")
    if ctrl["source"] != dict(
        json.loads(json.dumps(source)), affinity=ctrl["source"]["affinity"]
    ):
        raise ValueError("different spectral control")
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    shape, _ = ce_outer.structure(name)
    m = ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
    with ThreadPoolExecutor(3) as pool:
        variants = [replace(m, shape, specs[j][0], pool) for j in control_indices]
    prep = perf_counter() - start
    print("exact", prep, flush=True)
    calc = ce_field_fast.solve_fields(
        basis,
        ce_outer.AUX,
        shape=shape,
        fields=[(v.sum(axis=0), e) for v, e, _ in variants],
        workers=3,
    )
    rows = []
    s = m.intor_symmetric("int1e_ovlp")
    dip = -m.intor_symmetric("int1e_r", comp=3)
    for j, (item, case) in enumerate(zip(calc, control_indices, strict=True)):
        gas, h, g, ground = item
        old = ctrl["variants"][case]
        v, _, audit = variants[j]
        if (
            audit["primitive_sha256"] != old["outer"]["primitive_sha256"]
            or audit["basis"] != old["outer"]["basis"]
            or audit["count"] != old["outer"]["count"]
            or audit["nuclear_Ha"] != old["outer"]["nuclear_Ha"]
            or any(
                ground[k]["basis_sha256"] != old["ground"][k]["basis_sha256"]
                for k in ("host", "gas", "ghost")
            )
        ):
            raise ValueError("changed exterior")
        row, coeff = ce_shells.optical(gas, h, g, atom)
        c = coeff["host"]
        row["metric"] = {k: ce_grid128._metric(t, s) for k, t in coeff.items()}
        audit["projected"] = [ce_host._summary(c.T @ op @ c) for op in v]
        b = row["bands"]
        field = ce_survey._lift(row["matrix_Ha"])
        replay = ce_grid128._bands(
            atom[2][[0, 6, 14, 18]], field, ce_survey._lift(c.T @ dip @ c)
        )
        row["replay"] = ce_survey._delta(replay, b)
        b.update(ce_precision.score(b["bands_cm1"], *ce_outer.studies(db, ion)))
        delta = np.subtract(b["bands_cm1"], old["bands"]["bands_cm1"])
        rows.append(
            dict(
                row, ground=ground, outer=audit, control=case, delta_cm1=delta.tolist()
            )
        )
        print(audit["basis"], b["bands_cm1"][:2], delta[:2], flush=True)
    wall = perf_counter() - start
    if (
        source != ce_outer.fingerprint()
        or digest != ce_structure.sha(path)
        or original != ce_structure.sha(controls)
    ):
        raise RuntimeError("source changed")
    source["sha256"][str(path.relative_to(ce_outer.ROOT))] = digest
    return dict(
        source=source,
        index=index,
        geometry=name,
        rows=rows,
        load=load + [os.getloadavg()[0]],
        control_sha=original,
        field_s=prep,
        wall_excluding_gw_s=wall,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


def combine(folder):
    common = None
    results = []
    for i in CASES:
        record = json.loads((folder / f"exact{i}.json").read_bytes())
        src = record.pop("source")
        record["affinity"] = src.pop("affinity")
        if common is None:
            common = src
        if (
            src != common
            or record["index"] != i
            or record["control_sha"] != ce_structure.sha(folder / f"row{i}.json")
        ):
            raise ValueError("changed comparison")
        results.append(record)
    for path, digest in common["sha256"].items():
        if ce_structure.sha(ce_outer.ROOT / path) != digest:
            raise ValueError("different source")
    return dict(source=common, cases=results)


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[2], combine(folder))
    else:
        i = int(sys.argv[1])
        ce_structure.dump(folder / f"exact{i}.json", run(sys.argv[2], folder, i))
