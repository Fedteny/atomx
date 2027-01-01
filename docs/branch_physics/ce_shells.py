"""Fixed B-direction Ce f,d frame with a nested oxygen polarization ladder."""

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
    ce_environment,
    ce_fd,
    ce_ground,
    ce_highfield,
    ce_host,
    ce_multid,
    ce_multipole,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_radial_check,
    ce_speed,
    ce_structure,
    ce_tile,
    ce_tile_ghost,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_radial_check.__file__).with_suffix(".json")
LARGE = "cc-pv5z-jkfit"
SETTINGS = (
    ("def2-qzvp", ce_oxygen.AUX),
    ("def2-qzvp", LARGE),
    ("cc-pvqz", LARGE),
    ("cc-pv5z-spdf", LARGE),
    ("cc-pv5z-spdfg", LARGE),
    ("cc-pv5z", LARGE),
    ("cc-pv5z", ce_oxygen.AUX),
    ("def2-qzvpd", LARGE),
)


def oxygen(name):
    from pyscf import gto

    if name not in {b for b, _ in SETTINGS}:
        raise ValueError("unregistered oxygen basis")
    if name.startswith("cc-pv5z-"):
        maximum = {"cc-pv5z-spdf": 3, "cc-pv5z-spdfg": 4}[name]
        return [s for s in gto.basis.load("cc-pv5z", "O") if s[0] <= maximum]
    return name


def identity(i):
    s = ce_radial_check.identity()
    name, aux = SETTINGS[i]
    s.update(
        baseline="727b75bc568120ea5482e6e3fab5bdb4510ff8c0",
        oxygen_basis=name,
        auxiliary_basis={"Ce": ce_oxygen.AUX, "O": aux},
    )
    for f in (
        __file__,
        BASE,
        ce_ground.__file__,
        ce_tile.__file__,
        ce_tile_ghost.__file__,
        ce_multipole.__file__,
        ce_radial_check.__file__,
        ce_highfield.__file__,
    ):
        path = Path(f).resolve()
        s["sha256"][str(path.relative_to(BASE.parents[2]))] = ce_structure.sha(path)
    return s


def endpoint(gas, mf, shells):
    _, c, _, projection = ce_project.project(gas, mf)
    steps = []
    for shell in shells:
        c, report = ce_multid._expand(mf, c, shell)
        steps.append(report)
    if c.shape[1] != 36:
        raise ValueError("incomplete f,d subspace")
    h, u, info = ce_multid._reduce(c.T @ mf.get_fock() @ c, 12)
    return (
        h,
        c @ u,
        dict(
            info,
            projection=projection,
            steps=steps,
            levels_Ha=np.linalg.eigvalsh(h).tolist(),
        ),
    )


def optical(gas, host, ghost, atom):
    cg = ce_project.project(gas, host)[0]
    fs, _ = ce_fd.higher_f(gas, cg)
    shells = [d for d, _ in ce_multid._channels(gas, cg)] + fs
    h, c, r = endpoint(gas, host, shells)
    hg, cg, rg = endpoint(gas, ghost, shells)
    delta = h - hg
    orbs, bsp, diag = atom
    target = np.diag(diag) + ce_project.lift(delta, orbs, bsp)
    pred = ce_vertex._bands(host, c, orbs, bsp, target)
    return dict(
        inside=r,
        empty=rg,
        increment=ce_host._summary(delta),
        matrix_Ha=delta.tolist(),
        bands=pred,
    ), dict(host=c, ghost=cg)


def sample(i, db, folder):
    if i not in range(len(SETTINGS)):
        raise ValueError("unknown oxygen case")
    s = identity(i)
    if len(s["affinity"]) not in (2, 3) or set(s["threads"].values()) != {"1"}:
        raise ValueError("pin two or three CPUs and one BLAS thread")
    name, aux = SETTINGS[i]
    start, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        job = pool.submit(ce_multipole.solve, 126, len(s["affinity"]) - 1)
        gas, host, ghost, ground = ce_highfield.solve(oxygen(name), aux)
        load.append(os.getloadavg()[0])
        orbs, bsp, diag, ion = job.result()
    result, frames = optical(gas, host, ghost, (orbs, bsp, diag))
    obs = ce_vertex.score(ion, db)
    studies = dict(paterek=ce_efg.read(db), zapadlik=ce_mg.read(db))
    result["bands"].update(
        ce_precision.score(result["bands"]["bands_cm1"], obs, studies)
    )
    wall = perf_counter() - start
    load.append(os.getloadavg()[0])
    base = json.loads(BASE.read_bytes())
    check = ce_speed.check_ion(ion, base["ion"])
    if s != identity(i):
        raise RuntimeError("source changed")
    print("complete", i, wall, result["bands"]["bands_cm1"][:2], flush=True)
    row = dict(
        result,
        case=i,
        source=s,
        ion=ion,
        ground=ground,
        wall_s=wall,
        load=load,
        check_ion=check,
        studies=studies,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    with (folder / f"shell{i}.npz").open("xb") as f:
        np.savez(f, **frames)
    ce_structure.dump(folder / f"shell{i}.json", row)


def overlap(a, b, frames):
    from pyscf import gto

    xyz = ce_angles.geometry("B_dir")[4][:8]
    left, right = [
        ce_environment.molecule(xyz, oxygen_basis=oxygen(SETTINGS[i][0]))
        for i in (a, b)
    ]
    s = gto.intor_cross("int1e_ovlp", left, right)
    result = {}
    for key in ("host", "ghost"):
        v = np.linalg.svd(frames[a][key].T @ s @ frames[b][key], compute_uv=False) ** 2
        if not (len(v) == 12 and v[0] < 1 + 1e-10 and v[-1] > 0.5):
            raise ArithmeticError("inconsistent radial frame")
        result[key] = v.tolist()
    return result


def combine(folder):
    rows, frames = [], []
    for i in range(len(SETTINGS)):
        row = json.loads((folder / f"shell{i}.json").read_bytes())
        s = json.loads(json.dumps(identity(i)))
        if row["case"] != i or row["source"] != dict(
            s, affinity=row["source"]["affinity"]
        ):
            raise ValueError("different calculation input")
        with np.load(folder / f"shell{i}.npz") as f:
            frames.append(dict(f))
        rows.append(row)
    comparisons = []
    for a, b in ((0, 1), (1, 2), (1, 7), (2, 5), (3, 4), (4, 5), (6, 5)):
        first, second = [rows[k] for k in (a, b)]
        dy = {
            k: np.subtract(second["bands"][k], first["bands"][k]).tolist()
            for k in ("bands_cm1", "oscillator_strength")
        }
        comparisons.append(
            dict(start=a, stop=b, principal_cos2=overlap(a, b, frames), delta=dy)
        )
    return dict(results=rows, comparisons=comparisons)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        ce_structure.dump(sys.argv[3], combine(Path(sys.argv[2])))
    else:
        sample(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
