"""Curvature audit in the scaled orbital and amplitude chart of ce_orbital.

The coordinates are precisely those minimized by the joint solver.
Their Hessian has the same inertia as the physical Hessian at a regular
stationary point. Its eigenvalues are coordinate dependent, not frequencies.
Positive Ritz values cannot certify stability outside the sampled span.
"""

from __future__ import annotations

import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from docs.branch_physics import (
    ce_bright,
    ce_ct,
    ce_defect,
    ce_mg,
    ce_orbital,
    ce_structure,
    ce_tdhf,
)

STEP = 2e-5
SEED = 3815
ROOT = Path(__file__).resolve().parent
BASE = ROOT / "ce_mg_results.json"


def _product(fun, x, v, h):
    return (fun(x + h * v)[1] - fun(x - h * v)[1]) / (2 * h)


def _audit(fun, x, directions):
    """Reorthogonalized Krylov iteration with an independent step check."""
    n = len(x)
    if not 1 <= directions <= min(80, n):
        raise ValueError("invalid subspace dimension")
    h = STEP
    rng = np.random.default_rng(SEED)
    q = np.empty((n, directions))
    hq = np.empty_like(q)
    v = rng.normal(size=n)
    for j in range(directions):
        if j:
            u = q[:, :j]
            for _ in range(2):
                v -= u @ (u.T @ v)
        norm = np.linalg.norm(v)
        if not norm > 1e-11:
            raise ArithmeticError("unresolved Krylov subspace")
        q[:, j] = v / norm
        hq[:, j] = _product(fun, x, q[:, j], h)
        v = hq[:, j].copy()
    metric = np.linalg.norm(q.T @ q - np.eye(directions))
    projected = q.T @ hq
    skew = np.linalg.norm(projected - projected.T)
    if not (metric < 1e-10 and skew < 1e-6):
        raise ArithmeticError("inconsistent projected curvature")
    symmetric = 0.5 * (projected + projected.T)
    values, rotation = np.linalg.eigh(symmetric)
    lowest = float(values[0])
    direction = q @ rotation[:, 0]
    check = _product(fun, x, direction, h / 2)
    rayleigh = float(direction @ check)
    if not abs(rayleigh - lowest) < 1e-6:
        raise ArithmeticError("unresolved step dependence")
    # Independent derivative of the scalar energy. Use a larger step to
    # avoid cancellation of the large closed-shell energy contributions.
    e0 = fun(x)[0]
    secants = []
    for step in (2e-3, 1e-3):
        lo, hi = (float(fun(x + a * direction)[0] - e0) for a in (-step, step))
        secants.append(
            dict(step=step, minus_Ha=lo, plus_Ha=hi, curvature=(hi + lo) / step**2)
        )
    if abs(secants[-1]["curvature"] - lowest) > 1e-4:
        raise ArithmeticError("energy curvature differs from gradient product")
    return dict(
        dimension=n,
        probed_dimension=directions,
        seed=SEED,
        step=h,
        metric_error=float(metric),
        skew_norm=float(skew),
        smallest_ritz=lowest,
        largest_ritz=float(values[-1]),
        prefix_dimension=min(20, directions),
        prefix_minimum=float(np.linalg.eigvalsh(symmetric[:20, :20])[0]),
        half_step_rayleigh=rayleigh,
        ritz_residual_norm=float(np.linalg.norm(check - lowest * direction)),
        energy_secants=secants,
        full_span=directions == n,
    )


def source():
    data = ce_mg.identity()
    for file in (__file__, ce_orbital.__file__, BASE):
        path = Path(file).resolve()
        data["sha256"][str(path.relative_to(ROOT.parents[1]))] = ce_structure.sha(path)
    return data


def run():
    """Fresh periodic six-coordinate calculation including the full TDHF solve."""
    inputs = source()
    if len(inputs["affinity"]) != 1 or set(inputs["threads"].values()) != {"1"}:
        raise RuntimeError("require single-threaded single-core execution")
    t, cpu = perf_counter(), process_time()
    load = [os.getloadavg()[0]]
    case = "octahedral"
    old = json.loads(BASE.read_bytes())["results"][case]["response"]
    mf, active, bath, environment = ce_defect.solve(case)
    occ, vir, gaps, ph, _, _ = ce_tdhf._pairs(mf, active, bath)
    position = mf.mol.intor_symmetric("int1e_r", comp=3)
    dipole = (occ.T @ position @ vir).reshape(3, gaps.size)
    projectors = ce_bright._projectors(mf, active, occ, vir)
    resp, density = ce_bright._interacting(
        mf, occ, vir, gaps, ph, ce_ct.NROOTS, dipole, projectors, exchange=True
    )
    x, y = resp["first_bright_ct"], old["tdhf"]["first_bright_ct"]
    if (
        x["multiplicity"] != 1
        or x["first_root"] != y["first_root"]
        or abs(x["energy_eV"] - y["energy_eV"]) > 1e-8
        or np.max(np.abs(np.subtract(x["f_tensor"], y["f_tensor"]))) > 1e-10
    ):
        raise ArithmeticError("different TDHF bright state")
    t1 = perf_counter()
    print("matched bright state", x["energy_eV"], t1 - t, flush=True)
    model = ce_orbital._Chart(mf, occ, vir, density, bath, 3)
    initial = model.value(model.initial)[0]
    if abs(initial - old["state_specific"]["three"]["initial_Ha"]) > 1e-9:
        raise ArithmeticError("different initial singlet")
    root, lowest = ce_orbital._stationary(model)
    overlap, mu = model.observe(root)
    state = dict(
        initial_Ha=initial,
        relaxed_Ha=model.energy,
        gradient_Ha=model.orbital,
        coefficient_gradient_Ha=model.coefficient,
        initial_final_overlap=overlap,
        min_fidelity=lowest,
        transition_dipole_au=mu.tolist(),
        cycles=model.steps,
    )
    t2 = perf_counter()
    load.append(os.getloadavg()[0])
    print("stationary", state, t2 - t1, flush=True)
    audit = _audit(model.value, root, 50)
    if inputs != source():
        raise RuntimeError("inputs changed")
    load.append(os.getloadavg()[0])
    end = perf_counter()
    return dict(
        source=inputs,
        case=case,
        environment=environment,
        line=x,
        roots_requested=ce_ct.NROOTS,
        configuration=state,
        curvature=audit,
        through_tdhf_s=t1 - t,
        stationarity_s=t2 - t1,
        curvature_s=end - t2,
        wall_s=end - t,
        cpu_s=process_time() - cpu,
        load=load,
        load_ok=max(load) < 16,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[1], run())
