"""Recompute the two periodic singlet endpoints and save signed AO snapshots.

The historical ce_ct_motion records do not contain wavefunctions. Reuse
the same coordinate charts and compare both endpoints to the pinned
e2616158 protocol before releasing any data for state interaction.
"""

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize

from atomx.constants import HARTREE_EV
from docs.branch_physics import (
    ce_bright,
    ce_ct_motion,
    ce_defect,
    ce_mobile,
    ce_orbital,
    ce_structure,
)

BASE = Path(ce_ct_motion.__file__).with_suffix(".json")
ROOT = BASE.parents[2]


def source():
    import pyscf

    src = ce_ct_motion._source()
    src.update(
        baseline="e261615820058b9c15c2629bd81c0da0a1ccdec3", pyscf=pyscf.__version__
    )
    for path in (Path(__file__).resolve(), BASE):
        src["sha256"][str(path.relative_to(ROOT))] = ce_structure.sha(path)
    return src


def _released(model, mobile, x):
    # Keep both finite rotation stages, including the change of chart.
    free = ce_ct_motion._Free(model, mobile, x)
    for nstep in (48, 150):
        opt = minimize(
            free.value,
            free.start,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=nstep, maxcor=35, ftol=1e-14, gtol=1e-10),
        )
        free = ce_ct_motion._Free(model, free, opt.x)
    root = free.start
    xs, gs = [], []
    for _ in range(180):
        _, g = free.value(root)
        if free.orbital < 1e-8 and free.particle < 1e-8 and free.coefficient < 1e-9:
            return free, root
        xs = (xs + [root])[-48:]
        gs = (gs + [g])[-48:]
        dx, dg = np.diff(xs, axis=0), np.diff(gs, axis=0)
        fit = np.linalg.lstsq(dg.T, g, rcond=None)[0]
        root = root - g - fit @ (dx - dg)
    raise ArithmeticError("released endpoint is not stationary")


def _capture(chart, x, reference):
    e, _ = chart.value(x)
    overlap, mu = chart.observe(x)
    o, c, _, _ = chart.unpack(x)
    if not (
        abs(e * HARTREE_EV - reference["energy_eV"]) < 1e-8
        and abs(overlap**2 - reference["fidelity"]) < 1e-8
        and np.linalg.norm(mu - reference["transition_dipole_au"]) < 1e-8
        and max(chart.orbital, chart.particle) < 1e-8
        and chart.coefficient < 1e-9
    ):
        raise ArithmeticError("changed stationary endpoint")
    info = dict(
        energy_eV=e * HARTREE_EV,
        original_overlap=overlap,
        mu_au=mu.tolist(),
        orbital_Ha=chart.orbital,
        particle_Ha=chart.particle,
        coefficient_Ha=chart.coefficient,
    )
    return info, (o, chart.p, c)


def _case(folder, bvs):
    t, cpu = perf_counter(), process_time()
    ref = json.loads(BASE.read_bytes())["results"][int(bvs)]
    mf, active, bath, env = ce_defect.solve("octahedral", constrained=bvs)
    t0 = perf_counter()
    print("ground", bvs, t0 - t, flush=True)
    o, v, d, response, q = ce_ct_motion._response(mf, active, bath)
    line = response["first_bright_ct"]
    if not (
        ref["constrained"] == bvs
        and response["n_roots"] == ref["n_roots"] == 96
        and env["stationary"]["basis_sha256"]
        == ref["environment"]["stationary"]["basis_sha256"]
        and env["stationary"]["electrons"] == 106
        and abs(
            env["stationary"]["energy_Ha"]
            - ref["environment"]["stationary"]["energy_Ha"]
        )
        < 1e-9
        and line["first_root"] == ref["bright"]["first_root"]
        and abs(line["energy_eV"] - ref["bright"]["energy_eV"]) < 1e-8
        and np.linalg.norm(np.subtract(line["f_tensor"], ref["bright"]["f_tensor"]))
        < 1e-9
    ):
        raise ArithmeticError("different SCF or optical reference")
    t1 = perf_counter()
    print("TDHF", bvs, t1 - t, flush=True)
    model = ce_orbital._Chart(mf, o, v, d, bath, 3)
    x, _ = ce_mobile._locked(model)
    mobile = ce_mobile._Mobile(model, x)
    root = ce_mobile._stationary(mobile)
    start, a = _capture(mobile, root, ref["release"]["first"])
    t2 = perf_counter()
    print("anchor", bvs, start["energy_eV"], t2 - t, flush=True)
    free, y = _released(model, mobile, root)
    stop, b = _capture(free, y, ref["release"]["last"])
    t3 = perf_counter()
    print("released", bvs, stop["energy_eV"], t3 - t, flush=True)
    span = (
        ((model.o.T @ model.s @ o) @ q.T.reshape(-1, o.shape[1], v.shape[1]))
        .reshape(q.shape[1], -1)
        .T
    )
    hole, electron, _ = ce_bright._projectors(mf, active, model.o, v)
    path = folder / f"ct{int(bvs)}.npz"
    with path.open("xb") as out:
        np.savez(
            out,
            s=model.s,
            h=mf.get_hcore(),
            z=model.z,
            bath=bath,
            position=model.position,
            ground=model.o,
            vir=v,
            hole=hole,
            electron=electron,
            span=span,
            occ=np.stack((a[0], b[0], model.o)),
            particles=np.stack((a[1], b[1], model.p)),
            amplitudes=np.stack((a[2], b[2], model.x0)),
            coordinates_bohr=mf.mol.atom_coords(),
            charges=mf.mol.atom_charges(),
        )
    return dict(
        constrained=bvs,
        sha256=ce_structure.sha(path),
        environment=env,
        endpoints=[start, stop],
        n_roots=response["n_roots"],
        bright=line,
        ct_span_size=q.shape[1],
        response_residual_Ha=response["residual_Ha"],
        response_metric_error=response["metric_error"],
        ground_s=t0 - t,
        response_s=t1 - t0,
        anchor_s=t2 - t1,
        release_s=t3 - t2,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run(folder):
    src = source()
    if len(src["affinity"]) != 2 or set(src["threads"].values()) != {"1"}:
        raise RuntimeError("pin two CPUs with serial BLAS")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(_case, [folder] * 2, [False, True]))
    if src != source():
        raise RuntimeError("source changed")
    load.append(os.getloadavg()[0])
    return dict(
        source=src,
        results=results,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1])
    ce_structure.dump(dest / "ct_states.json", run(dest))
