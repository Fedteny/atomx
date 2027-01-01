"""ABBA for one *fresh* 132-spline gas + diffuse CeO8 + 32 exterior ions.

Warm compiler/disk caches only. One process per measurement. The reference
uses the original uncompressed exchange transformation and PySCF solver.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from docs.branch_physics import (
    ce_aimp,
    ce_compensation,
    ce_environment,
    ce_field_fast,
    ce_ground,
    ce_highfield,
    ce_joint,
    ce_multipole,
    ce_outer,
    ce_oxygen,
    ce_precision,
    ce_shells,
    ce_speed,
    ce_structure,
    ce_tile_ghost,
)

ORDER = ("dense", "block", "block", "dense")
BASIS = "aug-cc-pvtz"


def source():
    src = ce_outer.fingerprint()
    p = Path(__file__).resolve()
    src["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(src, inner=BASIS, aux=ce_outer.AUX, exterior=list(ce_outer.MAIN))


def dense(shape, extra, nuclear):
    """ce_highfield reference with the same additional short-range operator."""
    from pyscf import df, gto

    start = perf_counter()
    xyz = shape[4]
    mol = ce_environment.molecule(xyz[:8], oxygen_basis=BASIS)
    mol.max_memory = 12000
    gas = ce_ground._reference(ce_environment.molecule(None))
    gas.kernel()
    ga = ce_joint._audit(gas, ce_oxygen.AUX)
    host = ce_ground._reference(mol)
    host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O": ce_outer.AUX}
    size = ce_highfield.budget(
        mol.nao, df.addons.make_auxmol(mol, host.with_df.auxbasis).nao, 480
    )
    trial = ce_ground._reference(
        gto.M(
            atom=[("Ce", mol.atom_coord(0))]
            + [("ghost-O", x) for x in mol.atom_coords()[1:]],
            unit="bohr",
            charge=4,
            ecp=mol._ecp,
            verbose=0,
            max_memory=mol.max_memory,
            basis={"Ce": mol._basis["Ce"], "ghost-O": mol._basis["O"]},
        )
    )
    trial.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "ghost-O": ce_outer.AUX}
    trial.with_df.auxmol = df.addons.make_auxmol(trial.mol, trial.with_df.auxbasis)
    ce_tile_ghost._same_functions(mol, trial.mol)
    if trial.mol.nelectron != 26 or trial.mol._ecp != gas.mol._ecp:
        raise ValueError("different Ce core")
    seed = ce_environment._ionic_guess(gas, mol, BASIS)
    frame = ce_ground._basis(mol)
    h, enuc = ce_ground._hamiltonian(mol, shape, frame)
    ions = ce_ground._ions(shape[5][8:], xyz[8:], False)
    a, const, field, u, bath = ce_compensation._bath(mol, ions, shape, 0.75)
    if len(bath) != 480:
        raise ValueError("unexpected bath")
    env = SimpleNamespace(
        h=h + extra, nuc=enuc + nuclear, a=a, const=const, field=field, u=u, bath=bath
    )
    host.with_df.build()
    ce_tile_ghost._same_functions(host.with_df.auxmol, trial.with_df.auxmol)
    if not isinstance(host.with_df._cderi, np.ndarray):
        raise MemoryError("expected resident factors")
    host.with_df._cderi.flags.writeable = False
    trial.with_df._cderi = host.with_df._cderi
    t = perf_counter()
    op = ce_highfield.Factors(host, frame)
    transform = perf_counter() - t
    host, hr = ce_highfield._scf(host, seed, op, env=env)
    ghost, gr = ce_highfield._scf(trial, ce_oxygen._bare(gas, trial), op)
    return (
        gas,
        host,
        ghost,
        dict(
            gas=ga,
            host=hr,
            ghost=gr,
            frame=op.report,
            workspace_bytes=size,
            through_preparation_s=t - start,
            transform_s=transform,
            wall_s=perf_counter() - start,
        ),
    )


def run(i, db, folder):
    s = source()
    if (
        not 0 <= i < len(ORDER)
        or len(s["affinity"]) != 6
        or set(s["threads"].values()) != {"1"}
    ):
        raise ValueError("pin six logical CPUs and one thread per kernel")
    method = ORDER[i]
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), os.times()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        worker = pool.submit(ce_multipole.solve, 132, 3)
        shape, _ = ce_outer.structure("common")
        m = ce_environment.molecule(shape[4][:8], oxygen_basis=BASIS)
        op, enuc, audit = ce_aimp.terms(m, shape, *ce_outer.MAIN)
        extra = op.sum(axis=0)
        if method == "dense":
            gas, h, g, ground = dense(shape, extra, enuc)
        else:
            gas, h, g, ground = ce_field_fast.solve(
                BASIS,
                ce_outer.AUX,
                shape=shape,
                extra=extra,
                extra_nuclear=enuc,
                workers=3,
            )
        through_host = perf_counter() - start
        orbs, bsp, diag, ion = worker.result()
    joined = perf_counter() - start
    load.append(os.getloadavg()[0])
    row, _ = ce_shells.optical(gas, h, g, (orbs, bsp, diag))
    row["bands"].update(
        ce_precision.score(row["bands"]["bands_cm1"], *ce_outer.studies(db, ion))
    )
    elapsed = perf_counter() - start
    used = sum(os.times()[:4]) - sum(cpu[:4])
    load.append(os.getloadavg()[0])
    if s != source():
        raise RuntimeError("changed sources")
    f = folder / f"arm{i}.npz"
    with f.open("xb") as stream:
        np.savez(
            stream,
            host=h.make_rdm1(),
            ghost=g.make_rdm1(),
            gas=gas.make_rdm1(),
            core=h.get_hcore(),
            field=extra,
            increment=row["matrix_Ha"],
        )
    result = dict(
        method=method,
        source=s,
        ground=ground,
        bands=row["bands"],
        ion=ion,
        wall_s=elapsed,
        cpu_s=used,
        through_host_s=through_host,
        through_join_s=joined,
        outer_s=audit["wall_s"],
        load=load,
        sha=ce_structure.sha(f),
        peak_KiB=[
            resource.getrusage(r).ru_maxrss
            for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
    )
    ce_structure.dump(folder / f"arm{i}.json", result)
    print(i, method, elapsed, used, ground["transform_s"], load, flush=True)


def check(a, b, x, y):
    err = ce_speed.check_ion(a["ion"], b["ion"])
    for label in ("host", "ghost", "gas"):
        u, v = (r["ground"][label] for r in (a, b))
        for k in ("basis_sha256", "electrons", "nao", "naux"):
            if u[k] != v[k]:
                raise ArithmeticError(f"different {label} {k}")
        if not max(u["gradient_Ha"], v["gradient_Ha"]) < 1e-10:
            raise ArithmeticError("unconverged SCF")
        err[label + "_energy_Ha"] = abs(u["energy_Ha"] - v["energy_Ha"])
    for key in ("host", "ghost", "gas", "core", "field", "increment"):
        if x[key].shape != y[key].shape:
            raise ValueError("changed representation")
        err[key] = float(np.max(abs(x[key] - y[key])))
    for k in ("bands_cm1", "oscillator_strength"):
        err[k] = float(np.max(abs(np.subtract(a["bands"][k], b["bands"][k]))))
    for key, value in err.items():
        if not value < (1e-6 if key == "bands_cm1" else 1e-10):
            raise ArithmeticError(f"{key} mismatch {value}")
    return err


def ratios(rows):
    if tuple(r["method"] for r in rows) != ORDER:
        raise ValueError("unpaired timing")

    def times(r):
        gr = r["ground"]
        return np.array(
            [
                r["wall_s"],
                r["cpu_s"],
                gr["wall_s"],
                gr["transform_s"],
                gr["host"]["scf_s"] + gr["ghost"]["scf_s"],
            ]
        )

    keys = ["end_to_end", "cpu", "ground", "transform", "scf"]
    t = np.stack(list(map(times, rows)))
    if not (np.isfinite(t).all() and np.min(t) > 0):
        raise ValueError("invalid timing")
    good = all(
        len(r["load"]) == 3 and all(0 <= v < 16 for v in r["load"]) for r in rows
    )
    a, b = t[[0, 3]], t[[1, 2]]
    return dict(
        load_ok=good,
        pairs=[dict(zip(keys, r.tolist(), strict=True)) for r in a / b],
        ratio=dict(zip(keys, (a.sum(0) / b.sum(0)).tolist(), strict=True)),
        tenfold=bool(good and np.min(a[:, 0] / b[:, 0]) >= 10),
    )


def combine(folder):
    rows = []
    s = json.loads(json.dumps(source()))
    ref = None
    for i, method in enumerate(ORDER):
        row = json.loads((folder / f"arm{i}.json").read_bytes())
        f = folder / f"arm{i}.npz"
        if (
            row.pop("source") != s
            or row["sha"] != ce_structure.sha(f)
            or row["method"] != method
        ):
            raise ValueError("unmatched crossover inputs")
        with np.load(f) as data:
            if ref is None:
                ref = dict(data)
            row["error"] = check(rows[0] if rows else row, row, ref, data)
        rows.append(row)
    return dict(source=s, runs=rows, **ratios(rows))


if __name__ == "__main__":
    folder = Path(sys.argv[3])
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[2], combine(folder))
    else:
        run(int(sys.argv[1]), sys.argv[2], folder)
