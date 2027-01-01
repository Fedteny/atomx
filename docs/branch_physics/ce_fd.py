"""Complete the scalar Ce f,d virtual shells on both sides of the optical subtraction."""

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from docs.branch_physics import (
    ce_angles,
    ce_gwfast,
    ce_host,
    ce_joint,
    ce_modes,
    ce_multid,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_speed,
    ce_structure,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_multid.__file__).with_suffix(".json")


def higher_f(gas, reference):
    """Resolve complete sevenfold subspaces. Internal gauges cancel in the Ritz map."""
    mol = gas.mol
    loc = mol.ao_loc_nr()
    idx = np.concatenate(
        [
            np.arange(loc[k], loc[k + 1])
            for k in range(mol.nbas)
            if mol.bas_angular(k) == 3
        ]
    )
    if len(idx) != 21:
        raise ValueError("need the three scalar Ce f shells")
    s, occ = ce_project._occupied(gas)
    f = gas.get_fock()
    e, u = eigh(f[np.ix_(idx, idx)], s[np.ix_(idx, idx)])
    c = np.zeros((len(f), len(e)))
    c[idx] = u
    if not (
        np.max(np.ptp(e.reshape(3, 7), axis=1)) < 1e-8
        and min(np.diff(e[::7])) > 1e-8
        and np.linalg.norm(f @ c - (s @ c) * e) < 1e-8
        and np.linalg.norm(occ.T @ s @ c) < 1e-8
        and np.linalg.norm(c[:, 7:].T @ s @ reference) < 1e-8
        and np.linalg.svd(c[:, :7].T @ s @ reference[:, :7], compute_uv=False)[-1]
        > 1 - 1e-10
    ):
        raise ValueError("ambiguous f radial subspace")
    return np.split(c[:, 7:], 2, axis=1), e[::7].tolist()


def endpoint(gas, mf, shells):
    _, c, _, projection = ce_project.project(gas, mf)
    f = mf.get_fock()
    out = {}
    for i, shell in enumerate(shells):
        c, info = ce_multid._expand(mf, c, shell)
        if i == 0:
            continue
        h, u, stats = ce_multid._reduce(c.T @ f @ c, 12)
        out[f"f{i}d3"] = (
            h,
            c @ u,
            dict(stats, expansion=info, levels_Ha=np.linalg.eigvalsh(h).tolist()),
        )
    return out, dict(
        projection=projection,
        reference=ce_joint._audit(mf, ce_oxygen.AUX),
        spaces={k: v[2] for k, v in out.items()},
    )


def compute(basis, ion):
    t = perf_counter()
    shape = ce_angles.geometry("B_dir")
    g, r, _ = ce_joint._initial(shape, basis)
    r.mol.max_memory = 4200
    gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
    del g, r
    ghost, _, _ = ce_oxygen._ghost(gas, ref)
    cluster, _, pol = ce_modes.polarize(ref, 0.75, geometry=shape)
    cg = ce_project.project(gas, cluster)[0]
    fs, energies = higher_f(gas, cg)
    shells = [d for d, _ in ce_multid._channels(gas, cg)] + fs
    left, gl = endpoint(gas, ghost, shells)
    right, cl = endpoint(gas, cluster, shells)
    bands, frames = {}, {}
    orbs, bsp, diag = ion
    for name, (h, active, _) in right.items():
        delta = h - left[name][0]
        target = np.diag(diag) + ce_project.lift(delta, orbs, bsp)
        bands[name] = dict(
            ce_vertex._bands(cluster, active, orbs, bsp, target),
            increment_cm1=ce_host._summary(delta),
        )
        frames[name] = (active, left[name][1])
    old = json.loads(BASE.read_bytes())["results"][basis]["bands"]["radial3"]
    for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        if not np.max(abs(np.subtract(old[k], bands["f1d3"][k]))) < tol:
            raise ArithmeticError("initial optical frame changed")
    print(basis, {k: v["bands_cm1"][:2] for k, v in bands.items()}, flush=True)
    return dict(
        bands=bands,
        cluster=cl,
        ghost=gl,
        polarization=pol,
        f_levels_Ha=energies,
        wall_s=perf_counter() - t,
    ), frames


def identity():
    s = ce_multid.identity()
    s.update(
        screened_basis=None, scalar_d_shell_counts=[3], scalar_f_shell_counts=[1, 2, 3]
    )
    for f in (BASE, Path(__file__).resolve()):
        s["sha256"][str(f.relative_to(BASE.parents[2]))] = ce_structure.sha(f)
    return s


def run(db):
    s = identity()
    if len(s["affinity"]) != 2 or set(s["threads"].values()) != {"1"}:
        raise RuntimeError("use two cores and one thread per worker")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        orbs, bsp, diag, ion = pool.submit(ce_gwfast.solve, 120).result()
        load.append(os.getloadavg()[0])
        check = ce_speed.check_ion(ion, json.loads(BASE.read_bytes())["ion"])
        jobs = {
            b: pool.submit(compute, b, (orbs, bsp, diag))
            for b in reversed(ce_oxygen.BASIS)
        }
        rows, frames = {}, {}
        for b in ce_oxygen.BASIS:
            rows[b], frames[b] = jobs[b].result()
    obs = ce_vertex.score(ion, db)
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    for row in rows.values():
        for pred in row["bands"].values():
            pred.update(ce_precision.score(pred["bands_cm1"], obs, studies))
    spans = {
        k: ce_oxygen._principal_angles({b: f[k] for b, f in frames.items()})
        for k in frames[ce_oxygen.BASIS[0]]
    }
    if identity() != s:
        raise RuntimeError("input changed")
    load.append(os.getloadavg()[0])
    return dict(
        source=s,
        results=rows,
        ion=ion,
        check_ion=check,
        studies=studies,
        subspace_overlaps=spans,
        load=load,
        load_ok=max(load) < 16,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
