"""Reconstruct a free CeO16 stationary state and all DF couplings in D2.

No frozen oxygen orbitals, fitted shifts or changes to the preassigned
doublets. All 93 occupied orbitals are mutually orthogonal in the full
metric. The induced environment omits the sixteen quantum oxygens.
"""

import hashlib
import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_aimp,
    ce_bath,
    ce_grid128,
    ce_ground,
    ce_light_frame,
    ce_modes,
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_survey,
)

BASE = "804cc0e58c75b2eee9ca5e0d091a027a3c4eac13"
HERE = ce_outer.HERE
CASES = {"film": 1, "paterek": 0, "film_aug": 3, "paterek_aug": 2}


def identity():
    s = ce_mutual_panel.source()
    for f in (
        __file__,
        ce_modes.__file__,
        ce_light_frame.__file__,
        HERE / "ce_mutual.json",
    ):
        path = Path(f).resolve()
        s["sha256"][str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    s.update(baseline=BASE)
    return json.loads(json.dumps(s))


def canonical(host, c):
    """Diagonalize complete D2 blocks of the independently audited Fock matrix."""
    if (
        not host.converged
        or host.mol.nelectron != 186
        or not np.array_equal(host.mo_occ, np.repeat([2, 0], [93, host.mol.nao - 93]))
    ):
        raise ValueError("requires a converged 186-electron closed shell")
    x, _, g = ce_ground._basis(host.mol)
    f = host.get_fock()
    s = host.get_ovlp()
    levels = []
    orbitals = []
    labels = []
    for a in range(4):
        u = x[:, g == a]
        e, y = np.linalg.eigh(u.T @ f @ u)
        levels.extend(e)
        orbitals.extend((u @ y).T)
        labels.extend([a] * len(e))
    ix = np.argsort(levels)
    mo = np.array(orbitals)[ix].T
    labels = np.asarray(labels)[ix]
    e = np.asarray(levels)[ix]
    o, v = mo[:, :93], mo[:, 93:]
    active = c.T @ s @ v
    gap = e[None, 93:] - e[:93, None]
    audit = dict(
        metric=np.linalg.norm(mo.T @ s @ mo - np.eye(len(e))),
        eigen_Ha=np.linalg.norm(f @ mo - (s @ mo) * e),
        occupied=np.linalg.norm(o.T @ s @ host.mo_coeff[:, 93:]),
        active=np.linalg.norm(active @ active.T - np.eye(12)),
        projected=np.linalg.norm(o.T @ s @ c),
    )
    if not (gap.min() > 0 and all(float(t) < 1e-8 for t in audit.values())):
        raise ArithmeticError(f"unmatched stationary orbitals {audit}")
    return o, v, labels, gap, active, audit


def transform(host, c, shape, workers):
    from pyscf import lib

    o, v, labels, gap, active, audit = canonical(host, c)
    outer = ce_aimp.centers(shape, 8)
    mol = host.mol
    env = ce_mutual._bath(mol, shape, outer)
    h0, _ = ce_mutual._static(mol, shape, outer, ce_ground._basis(mol))
    dm = host.make_rdm1()
    pol, dh = ce_mutual.induced(env, dm)
    error = np.linalg.norm(h0 + dh - host.get_hcore())
    rhs = env.const + env.field @ ce_bath._pair(dm)
    if not (
        len(env.a) == 456
        and error < 1e-9
        and abs(2 * pol + rhs @ np.linalg.solve(env.a, rhs)) < 1e-10
    ):
        raise ArithmeticError("different static response")
    with mol.with_common_orig(mol.atom_coord(0)):
        mu = -mol.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    n, m = gap.shape
    df = host.with_df._cderi
    if not (n == 93 and m in (448, 520) and len(df) == 2774 and not df.flags.writeable):
        raise ValueError("unregistered density fitting space")
    oo = np.empty((len(df), n, n))
    ov = np.empty((len(df), n, m))
    vv = np.empty((len(df), m, m))
    fo = np.empty((456, n, m))
    ft = np.empty((456, 12, 12))

    def factor(i):
        sl = slice(i, i + 8)
        a = lib.unpack_tril(df[sl])
        r = a @ v
        oo[sl] = o.T @ a @ o
        ov[sl] = o.T @ r
        vv[sl] = v.T @ r

    def bath(i):
        sl = slice(i, i + 8)
        a = lib.unpack_tril(env.field[sl])
        fo[sl] = o.T @ a @ v
        ft[sl] = c.T @ a @ c

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(factor, range(0, len(df), 8)))
        list(pool.map(bath, range(0, 456, 8)))
    return (
        dict(
            oo=oo,
            ov=ov,
            vv=vv,
            labels=labels,
            fo=fo,
            ft=ft,
            active=active,
            gaps=gap,
            hessian=env.a,
            bare=c.T @ local @ c,
            dipole=o.T @ local @ v,
            cell=np.array(shape[0]),
        ),
        audit,
        float(error),
    )


def prepare(key, gas, folder):
    source = identity()
    workers = len(source["affinity"])
    if workers != 8 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin eight CPUs and single-threaded BLAS")
    i = CASES[key]
    name, ext = ce_mutual_panel.CONFIGS[i]
    old = json.loads((HERE / "ce_mutual.json").read_bytes())["rows"][i]
    start, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    atom, ion = ce_outer.restore(gas)
    shape, meta = ce_outer.structure(name)
    site = hashlib.sha256(
        np.hstack([shape[1], shape[2][:, None]]).tobytes()
    ).hexdigest()
    if not (
        old["index"] == i
        and old["structure"] == meta
        and old["site_sha256"] == site
        and old["outer"] == ext
        and old["inner"] == ce_mutual_panel.INNER
        and old["aux"] == ce_outer.AUX
        and old["ion_reference"] == ion["reference"]
        and old["radial_sha"] == ce_structure.sha(gas / "radial.npz")
    ):
        raise ValueError("changed stationary frame")
    g, ghost, clamp, host, ground = ce_mutual.solve(
        shape, ext, ce_mutual_panel.INNER, ce_outer.AUX, workers=workers
    )
    load.append(os.getloadavg()[0])
    ref = old["ground"]
    if not (
        all(
            ground[k] == ref[k]
            for k in ("basis_sha256", "geometry_sha256", "nao", "naux", "dipoles")
        )
        and all(
            abs(ground[k]["energy_Ha"] - ref[k]["energy_Ha"]) < 1e-8
            for k in ("ghost", "clamped", "free")
        )
        and ground["free"]["clamped"] == 0
        and ground["free"]["retained_gradient_Ha"] < 1e-10
    ):
        raise ArithmeticError("unmatched stationary energy")
    for k, h in (("clamped", clamp), ("free", host)):
        row, frame = ce_shells.optical(g, h, ghost, atom)
        replay = ce_survey._delta(row["bands"], old["variants"][k]["bands"])
        print(k, replay, flush=True)
    t = perf_counter()
    data, audit, error = transform(host, frame["host"], shape, workers)
    data.update(diag=atom[2], increment=np.array(row["matrix_Ha"]))
    test = ce_grid128._bands(
        atom[2][[0, 6, 14, 18]],
        ce_survey._lift(data["increment"]),
        ce_survey._lift(data["bare"]),
    )
    axes = ce_survey._delta(test, row["bands"])
    through = perf_counter() - start
    print("transformed", through, audit, error, flush=True)
    path = folder / (key + ".npz")
    with path.open("xb") as f:
        np.savez(f, **data)
    sha = ce_light_frame.digest(path)
    if source != identity():
        raise RuntimeError("changed frame source")
    load.append(os.getloadavg()[0])
    return dict(
        key=key,
        index=i,
        source=source,
        structure=meta,
        site_sha256=site,
        reference=ion["reference"],
        radial_sha=old["radial_sha"],
        inner=old["inner"],
        outer=ext,
        aux=old["aux"],
        ground=ground,
        bands=row["bands"],
        replay=replay,
        local_axes_check=axes,
        frame_sha=sha,
        canonical=audit,
        bath_error_Ha=error,
        through_optics_s=t - start,
        through_factors_s=through,
        wall_s=perf_counter() - start,
        load=load,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    k = sys.argv[1]
    dest = Path(sys.argv[3])
    ce_structure.dump(dest / (k + ".json"), prepare(k, Path(sys.argv[2]), dest))
