"""Real-space embedding and cross-basis controls on fixed Ce transitions.

Frozen exterior operators change the host SCF only. The gas and ghost are
unperturbed. One gas calculation per campaign. No geometry depends on an
observed photon energy.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from docs.branch_physics import (
    ce_aimp,
    ce_angles,
    ce_environment,
    ce_field_fast,
    ce_grid128,
    ce_ground,
    ce_host,
    ce_multipole,
    ce_precision,
    ce_shells,
    ce_structure,
    ce_survey,
    ce_vertex,
    ce_yag,
    transfer,
)
from scripts.experimental_sources import ce_efg, ce_film, ce_mg, ce_series

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "e261615820058b9c15c2629bd81c0da0a1ccdec3"
# x is *per formula*, not a site fraction. For the reported 0.5 at% the
# site-fraction interpretation is a scenario, not a measured cell.
TRANSFER = {
    transfer.PRIMARY: 0.024,
    transfer.SECOND: 0.015,
    "paterek": 0.006,
    "film": 0.05,
}
POWDER = ("x006", "x170", "x210")
AUX = ce_shells.LARGE
MAIN = ("cc-pvdz", 32)
CONTROL = ("none", 0)
CASES = ("cc-pvtz", "aug-cc-pvtz", "cc-pvqz", "aug-cc-pvqz", "cc-pv5z", "def2-qzvpd")


def _orbit(seed):
    """Apply the exact Ia-3d affine actions to the full input precision.

    The host generator is integer-valued at 1e-5 resolution. Extract each
    signed permutation by moving its general-position seed by one unit.
    """
    x = np.asarray(seed, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("bad oxygen coordinate")
    origin = np.rint(x * 1e5) / 1e5
    base = ce_yag._orbit(origin)
    if len(base) != 96:
        raise ValueError("expected general oxygen positions")
    rotations = []
    for axis in np.eye(3):
        displaced = ce_yag._orbit(origin + axis / 1e5)
        distance, index = cKDTree(displaced, boxsize=1).query(base)
        if len(np.unique(index)) != 96 or np.max(np.abs(distance - 1e-5)) > 1e-12:
            raise ValueError("ambiguous oxygen orbit")
        delta = (displaced[index] - base + 0.5) % 1 - 0.5
        rotations.append(np.rint(delta * 1e5))
    r = np.stack(rotations, axis=2)
    if not np.all(r @ r.transpose(0, 2, 1) == np.eye(3)):
        raise ArithmeticError("invalid crystal operations")
    return (base + r @ (x - origin)) % 1


def structure(name):
    base = ce_angles.geometry("B_dir")
    cell, sites, q, old, new, atoms = base
    if name == "common":
        return base, dict(geometry=name, cell_A=cell * ce_host.ANGSTROM)
    f = ce_series.facts()
    if name in POWDER:
        fraction, a, xyz = f["structures"][POWDER.index(name)]
        concentration = 3 * fraction
        source = "series average XRD"
    elif name in TRANSFER:
        concentration = TRANSFER[name]
        (x0, a0, r0), (x1, a1, r1) = f["transfer_structure"]["structures"]
        t = (concentration - x0) / (x1 - x0)
        if not 0 <= t <= 1:
            raise ValueError("no structural extrapolation")
        a = a0 + (a1 - a0) * t
        xyz = (np.asarray(r0) + t * np.subtract(r1, r0)).tolist()
        source = "nominal composition transfer, fixed local EXAFS and B directions"
    else:
        raise ValueError("unregistered structure")
    frac = sites / cell
    frac[q == -2] = (_orbit(xyz) - [0.125, 0, 0.25] + 0.5) % 1 - 0.5
    cell = a / ce_host.ANGSTROM
    shifted = frac * cell
    dist, ids = cKDTree(shifted).query(old)
    if (
        np.max(dist) > 0.2
        or len(np.unique(ids)) != 22
        or not np.array_equal(q[ids], np.repeat([-2.0, 3.0], [8, 14]))
    ):
        raise ValueError("changed coordination")
    old = shifted[ids]
    if name in POWDER:
        new = old.copy()
    ce_ground._orbits(new)
    ce_ground._orbits(shifted[q == -2])
    return (cell, shifted, q, old, new, atoms), dict(
        geometry=name,
        cell_A=a,
        oxygen_fractional=xyz,
        Ce_per_formula=concentration,
        source=source,
    )


def fingerprint():
    files = [
        __file__,
        ce_aimp.__file__,
        ce_field_fast.__file__,
        ce_grid128.__file__,
        ce_series.__file__,
        ce_series.FACTS,
        ce_survey.__file__,
        ce_film.__file__,
        ce_film.FACTS,
        ce_shells.__file__,
        ce_ground.__file__,
        HERE / "ce_grid128.json",
        HERE / "ce_survey.json",
    ]
    s = ce_shells.identity(5)
    for f in files:
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ROOT))] = ce_structure.sha(p)
    for key in (
        "oxygen_basis",
        "geometry",
        "local_structure",
        "boundary_sha256",
        "auxiliary_basis",
        "geometry_case",
        "oxygen_A",
        "screened_basis",
    ):
        s.pop(key, None)
    s.update(
        series_input=ce_series.DIGEST,
        external_shells="additive spherical O2- frozen density",
    )
    s.update(baseline=BASE, radial_splines=132, pole_budget=ce_multipole.budget(132))
    return s


def studies(db, ion):
    return ce_vertex.score(ion, db), dict(
        paterek=ce_efg.read(db),
        film=ce_film.read(db),
        zapadlik=ce_mg.read(db),
        series=ce_series.read(db),
    )


def model(index):
    if not 0 <= index < len(CASES) + len(TRANSFER) + len(POWDER):
        raise ValueError("unknown campaign")
    if index < len(CASES):
        name, basis = "common", CASES[index]
        specs = [CONTROL, MAIN]
        if index in (1, 3):
            specs += [("cc-pvdz", 8), ("cc-pvdz", 64), ("aug-cc-pvdz", 32)]
        if index == 1:
            specs += [("cc-pvtz", 32)]
    else:
        name = (*TRANSFER, *POWDER)[index - len(CASES)]
        basis = "aug-cc-pvtz"
        specs = [MAIN]
    return name, basis, specs


def _fields(mol, shape, specs):
    variants = []
    for basis, count in specs:
        if not count:
            variants.append((None, 0.0, dict(count=0)))
            continue
        ops, enuc, r = ce_aimp.terms(mol, shape, basis, count)
        variants.append((ops, enuc, r))
    return variants


def gas_source():
    source = ce_shells.identity(5)
    for f in (__file__, ce_grid128.__file__, HERE / "ce_grid128.json"):
        p = Path(f).resolve()
        source["sha256"][str(p.relative_to(ROOT))] = ce_structure.sha(p)
    for key in (
        "oxygen_basis",
        "auxiliary_basis",
        "geometry_case",
        "oxygen_A",
        "screened_basis",
        "geometry",
        "local_structure",
        "boundary_sha256",
    ):
        source.pop(key, None)
    source.update(
        baseline=BASE, radial_splines=132, pole_budget=ce_multipole.budget(132)
    )
    return source


def prepare(db, folder):
    from docs.branch_physics import ce

    s = gas_source()
    if len(s["affinity"]) != 3 or set(s["threads"].values()) != {"1"}:
        raise ValueError("pin three workers with single-threaded kernels")
    orbs, bsp, diag, ion = ce_multipole.solve(132, 3)
    ce_vertex.score(ion, db)
    if gas_source() != s:
        raise RuntimeError("changed sources")
    snapshot = {f"sp{i}": np.stack(orbs[k]) for i, k in enumerate(ce.KEYS)}
    snapshot.update(
        {k: bsp[k] for k in ("ks", "ksp", "ns", "nsp", "nv", "gr", "grw", "bsp_p")}
    )
    radial = folder / "radial.npz"
    with radial.open("xb") as f:
        np.savez(f, **snapshot)
    ce_structure.dump(
        folder / "ion.json", dict(source=s, ion=ion, sha=ce_structure.sha(radial))
    )


def restore(folder):
    from docs.branch_physics import ce

    reference = json.loads((folder / "ion.json").read_bytes())
    s = json.loads(json.dumps(gas_source()))
    if reference["sha"] != ce_structure.sha(folder / "radial.npz") or reference[
        "source"
    ] != dict(s, affinity=reference["source"]["affinity"]):
        raise ValueError("changed radial inputs")
    with np.load(folder / "radial.npz") as orb:
        orbs = {k: tuple(orb[f"sp{j}"]) for j, k in enumerate(ce.KEYS)}
        bsp = {
            k: orb[k] if orb[k].ndim else orb[k].item()
            for k in orb.files
            if not k.startswith("sp")
        }
    ion = reference["ion"]
    e = np.array([x["energy_Ha"] for x in ion["states"]])
    diag = np.repeat(e - e[0], [6, 8, 4, 6])
    return (orbs, bsp, diag), ion


def sample(index, db, folder, workers=3):
    name, basis, specs = model(index)
    source = fingerprint()
    if len(source["affinity"]) != workers or set(source["threads"].values()) != {"1"}:
        raise ValueError("pin workers and use single thread kernels")
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    shape, meta = structure(name)
    m = ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
    meta.update(
        inner_A=(np.linalg.norm(shape[4][:8], axis=1) * ce_host.ANGSTROM).tolist(),
        site_sha256=hashlib.sha256(
            np.hstack([shape[1], shape[2][:, None]]).tobytes()
        ).hexdigest(),
    )
    variants = _fields(m, shape, specs)
    fields = [(None if op is None else op.sum(axis=0), e) for op, e, _ in variants]
    pre = perf_counter() - start
    print("fields", index, name, basis, pre, flush=True)
    calc = ce_field_fast.solve_fields(
        basis, AUX, shape=shape, fields=fields, workers=workers
    )
    load.append(os.getloadavg()[0])
    atom, ion = restore(folder)
    result = []
    frames = {}
    for j, ((gas, h, g, ground), (op, _enuc, audit)) in enumerate(
        zip(calc, variants, strict=True)
    ):
        row, frame = ce_shells.optical(gas, h, g, atom)
        b = row["bands"]
        for key, c in frame.items():
            ce_grid128._metric(c, h.get_ovlp())
            frames[f"{j}_{key}"] = c
        if op is not None:
            c = frame["host"]
            projected = [ce_host._summary(c.T @ v @ c) for v in op]
            audit.update(projected=projected)
        result.append(dict(row, ground=ground, outer=audit))
        print("case", j, b["bands_cm1"][:2], flush=True)
    obs, lab = studies(db, ion)
    for row in result:
        b = row["bands"]
        b.update(ce_precision.score(b["bands_cm1"], obs, lab))
    wall = perf_counter() - start
    if source != fingerprint():
        raise RuntimeError("changed source")
    file = folder / f"row{index}.npz"
    with file.open("xb") as f:
        np.savez(f, **frames)
    return dict(
        index=index,
        structure=meta,
        basis=basis,
        auxiliary=AUX,
        source=source,
        radial_sha256=ce_structure.sha(folder / "radial.npz"),
        frame_sha256=ce_structure.sha(file),
        variants=result,
        field_s=pre,
        wall_excluding_gw_s=wall,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load + [os.getloadavg()[0]],
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], folder)
        sys.exit(0)
    i = int(sys.argv[1])
    ce_structure.dump(folder / f"row{i}.json", sample(i, sys.argv[2], folder))
