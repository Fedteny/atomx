"""Fresh charge and paired reference legs in the complete 120-spline SVP mode model.

Save the original signed coupling, all polar factors and diagonal pole
energies. Capture only the gas level offsets for the common phase gauge
used by ce_survey on both the energy and dipole matrices.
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

import numpy as np

from docs.branch_physics import (
    ce_angles,
    ce_fd,
    ce_gwfast,
    ce_joint,
    ce_modes,
    ce_multid,
    ce_oxygen,
    ce_permutation,
    ce_project,
    ce_screen_vertex,
    ce_speed,
    ce_structure,
)

BASE = Path(ce_permutation.__file__).with_suffix(".json")
ROOT = BASE.parents[2]


def identity():
    s = ce_permutation.identity()
    s.update(
        baseline="2b82de97ec86b8a2bb89740fc917a916b502a4be",
        exchange="charge and projected sources in polar(X), all spectators, static external bath",
    )
    for path in (BASE, Path(__file__)):
        p = path.resolve()
        s["sha256"][str(p.relative_to(ROOT))] = ce_structure.sha(p)
    return s


def endpoint(folder, name, gas, mf, bath, shells, previous):
    t = perf_counter()
    _, c, _, projection = ce_project.project(gas, mf)
    for shell in shells:
        c, _ = ce_multid._expand(mf, c, shell)
    ref = ce_joint._audit(mf, ce_oxygen.AUX)
    if (
        c.shape[1] != 36
        or ref["basis_sha256"] != previous["reference"]["basis_sha256"]
        or not abs(ref["energy_Ha"] - previous["reference"]["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("different scalar reference")
    poles, modes, response, matrices = ce_permutation._response(mf, c, bath)
    del modes["paired"]
    f = c.T @ mf.get_fock() @ c
    with mf.mol.with_common_orig(mf.mol.atom_coord(0)):
        dip = -mf.mol.intor_symmetric("int1e_r", comp=3)
    data = dict(poles=poles, f=f, mu=c.T @ dip @ c)
    controls = {}
    for branch in ("charge", "projected"):
        v = modes[branch]
        old = previous["spaces"][branch]
        err, centers = ce_permutation._augmented(f, poles, v, old)
        roots = np.array(old["energies_Ha"])
        aux = (centers.T @ v) / (roots[:, None] - poles)
        residual = np.linalg.norm(f @ centers + v @ aux.T - centers * roots, axis=0)
        norm = 1 / (1 + np.einsum("ij,ij->i", aux, aux))
        del aux
        if not (max(residual) < 1e-10 and np.max(abs(norm - old["residue"])) < 1e-9):
            raise ArithmeticError("different charge or projected control")
        data[f"{branch}_v"] = v
        data[f"{branch}_centers"] = centers
        controls[branch] = dict(residual_Ha=residual.tolist(), augmented_error=err)
    for i, (spin, idx, u) in enumerate(matrices):
        data.update({f"spin{i}": spin, f"idx{i}": idx, f"u{i}": u})
    path = folder / f"bare_{name}.npz"
    with path.open("xb") as stream:
        np.savez(stream, **data)
    return dict(
        reference=ref,
        projection=projection,
        response=response,
        sha=ce_structure.sha(path),
        controls=controls,
        n_matrices=len(matrices),
        wall_s=perf_counter() - t,
    )


def run(folder):
    src = identity()
    if len(src["affinity"]) != 3 or set(src["threads"].values()) != {"1"}:
        raise RuntimeError("pin three cores and one thread per kernel")
    previous = json.loads(BASE.read_bytes())
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        worker = pool.submit(ce_gwfast.solve, 120)
        shape = ce_angles.geometry("B_dir")
        g, r, _ = ce_joint._initial(shape, ce_screen_vertex.BASIS)
        gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
        del g, r
        ghost, _, _ = ce_oxygen._ghost(gas, ref)
        host, bath, polar = ce_modes.polarize(ref, 0.75, geometry=shape)
        cg = ce_project.project(gas, host)[0]
        fs, _ = ce_fd.higher_f(gas, cg)
        shells = [c for c, _ in ce_multid._channels(gas, cg)] + fs
        _, _, diag, report = worker.result()
    check = ce_speed.check_ion(report, previous["ion"])
    joined = perf_counter() - t
    print("fresh ground + GW", joined, flush=True)
    load.append(os.getloadavg()[0])
    endpoints = {}
    for key, mf, b in (("ghost", ghost, None), ("cluster", host, bath)):
        endpoints[key] = endpoint(folder, key, gas, mf, b, shells, previous[key])
        print(key, endpoints[key]["wall_s"], flush=True)
        load.append(os.getloadavg()[0])
    elapsed = perf_counter() - t
    if identity() != src:
        raise RuntimeError("source changed")
    return dict(
        source=src,
        through_ground_and_gw_s=joined,
        gas=report,
        check_ion=check,
        diag_Ha=diag.tolist(),
        polarization=polar,
        endpoints=endpoints,
        wall_s=elapsed,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    target = Path(sys.argv[1])
    ce_structure.dump(target / "bare.json", run(target))
