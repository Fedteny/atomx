"""Out-of-sample test of a local quadratic CT surface at displaced cages.

Probe the support of the lowest breathing-mode states. Retain the common
external force balancing the reference geometry. Compare ground and
adiabatic energies independently before testing the sum. These are
single-coordinate electronic potentials, not new vibronic lines.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from atomx.constants import HARTREE_EV
from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_compensation,
    ce_ct_mix,
    ce_ct_states,
    ce_ct_transport,
    ce_ct_vib,
    ce_defect,
    ce_displaced,
    ce_displaced_vib,
    ce_environment,
    ce_joint,
    ce_orbital,
    ce_structure,
    ce_valence,
)

POINTS = (0.10, 0.12)
ARCHIVE = Path(ce_displaced.__file__).with_suffix(".json")
TOL_EV = 0.01
ROOT = ce_ct_states.ROOT


def predict(case, q):
    """Fixed fine-step Hermitian electronic matrix and common force."""
    fine = case["physical"]["derivatives"][-1]
    h = np.diag(np.asarray(case["vertical_eV"]) / HARTREE_EV)
    h += q * np.asarray(fine["slope_Ha_bohr"]) + 0.5 * q**2 * np.asarray(
        fine["hessian_Ha_bohr2"]
    )
    return 0.5 * q**2 * fine["ground_curvature_Ha_bohr2"], h


def compare(case, q, ground, electronic):
    """Both observed energies are relative to their own ground reference."""
    g, h = predict(case, q)
    slope = case["physical"]["derivatives"][-1]["ground_slope_Ha_bohr"]
    delta = ground - case["center"]["ground"]["energy_Ha"] - slope * q
    exact = HARTREE_EV * np.array([delta, *electronic, *(delta + electronic)])
    estimate = HARTREE_EV * np.array(
        [g, *np.linalg.eigvalsh(h), *np.linalg.eigvalsh(h + g * np.eye(2))]
    )
    if not np.isfinite(exact).all() or not np.isfinite(estimate).all():
        raise ArithmeticError("invalid potential")
    return dict(
        order=["ground", "gap_low", "gap_high", "potential_low", "potential_high"],
        scf_eV=exact.tolist(),
        quadratic_eV=estimate.tolist(),
        scf_minus_quadratic_eV=(exact - estimate).tolist(),
        passed=bool(np.max(np.abs(exact - estimate)) < TOL_EV),
    )


def _release(env, seed):
    """Recenter after L-BFGS preconditioning to limit particle frame distortion."""
    t = perf_counter()
    initial = ce_displaced._Seed(env, seed, False).chart(False)
    frozen = initial.value(initial.start)[0]
    chart = initial
    steps = 0
    lowest = 1.0
    for size in (32, 64):
        opt = minimize(
            chart.value,
            chart.start,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=size, maxcor=35, ftol=1e-14, gtol=1e-10),
        )
        steps += opt.nfev
        current = ce_displaced._state(chart, opt.x)
        lowest = min(lowest, ce_displaced.overlap(env.s, seed, current))
        if not lowest > np.sqrt(0.5):
            raise ArithmeticError("lost CT branch during preoptimization")
        print("recenter", steps, lowest, chart.orbital, chart.particle, flush=True)
        chart = ce_displaced._Seed(env, current, False).chart(False)
    result, info = ce_displaced._stationary(env, current, False)
    final = ce_displaced.overlap(env.s, seed, result)
    if not final > np.sqrt(0.5):
        raise ArithmeticError("lost original branch")
    info.update(
        mapped_energy_Ha=frozen,
        relaxation_eV=(info["energy_Ha"] - frozen) * HARTREE_EV,
        min_recenter_overlap=lowest,
        preoptimization_calls=steps,
        original_seed_overlap=final,
        wall_s=perf_counter() - t,
    )
    return result, info


def _point(folder, idx):
    from pyscf import gto

    t, cpu = perf_counter(), process_time()
    tag, slot = divmod(idx, len(POINTS))
    q = POINTS[slot]
    row = json.loads((folder / "ct_states.json").read_bytes())["results"][tag]
    old = json.loads(ARCHIVE.read_bytes())["results"][tag]
    path = folder / f"ct{tag}.npz"
    if not (
        row["constrained"] == old["constrained"] == bool(tag)
        and ce_structure.sha(path) == row["sha256"]
    ):
        raise ValueError("changed orbital parent")
    with np.load(path) as f:
        origin, _ = ce_ct_transport._central(f)
        src = {
            k: f[k]
            for k in (
                "s",
                "ground",
                "vir",
                "occ",
                "particles",
                "amplitudes",
                "coordinates_bohr",
            )
        }
    data = json.loads(ce_defect.FILE.read_bytes())
    if tag:
        data = ce_valence.checked(
            json.loads(Path(ce_valence.__file__).with_suffix(".json").read_bytes())
        )
    shape, site = ce_defect.lattice(data, "octahedral")
    index = site["site_index"]
    _, mol, _ = ce_compensation.region(shape, index, "Mg", "def2-svp")
    if not np.allclose(mol.atom_coords(), src["coordinates_bohr"], atol=1e-12, rtol=0):
        raise ValueError("different center")
    cell, sites, charges, excluded = shape[:4]
    lattice = ewald(
        [cell] * 3,
        sites,
        charges,
        np.vstack((np.zeros(3), excluded)),
        *ce_environment._EWALD,
    )
    trial = ce_ct_vib._shift(shape, q)
    g, v = src["ground"], src["vir"]
    mf, bath, info = ce_ct_vib._reference(trial, index, lattice, 2 * g @ g.T)
    audit = ce_joint._audit(mf, ce_joint.AUXILIARIES[1])
    ref = old["center"]["ground"]
    if not (
        audit["basis_sha256"] == ref["basis_sha256"]
        and audit["electrons"] == 106
        and audit["nao"] == 181
        and audit["naux"] == 1166
        and info["oxygen_count"] == 162
        and audit["gradient_Ha"] < 1e-8
    ):
        raise ArithmeticError("changed ground")
    n = g.shape[1]
    cross = gto.intor_cross("int1e_ovlp", mf.mol, mol)
    o, w = mf.mo_coeff[:, :n], mf.mo_coeff[:, n:]
    fock = mf.get_fock()
    target, levels = ce_ct_transport._deep(o.T @ fock @ o)
    u, pc, qc = ce_ct_transport.protect(o.T @ cross @ g, target, origin)
    r, vc = ce_ct_vib._polar(w.T @ cross @ v)
    deep = o @ target[:, :8]
    o, w = o @ u, w @ r
    mapper = (o @ g.T + w @ v.T) @ src["s"]
    z, workspace = ce_orbital._factor(mf)
    env = SimpleNamespace(
        g=o,
        v=w,
        deep=deep,
        f=fock,
        s=mf.get_ovlp(),
        z=z,
        bath=bath,
        position=mf.mol.intor_symmetric("int1e_r", comp=3),
        ref=2 * o @ o.T,
        exchange=ce_orbital._gram(z @ o),
    )
    ground_s = perf_counter() - t
    print("ground", idx, q, ground_s, flush=True)
    states, points = [], []
    for j in range(2):
        seed = (
            mapper @ src["occ"][j],
            mapper @ src["particles"][j],
            src["amplitudes"][j],
        )
        try:
            state, diag = (
                ce_displaced._stationary(env, seed, True)
                if j == 0
                else _release(env, seed)
            )
        except ArithmeticError as err:
            return dict(
                index=idx,
                q_bohr=q,
                constrained=bool(tag),
                failure=str(err),
                ground=audit,
                endpoints=points,
                wall_s=perf_counter() - t,
                cpu_s=process_time() - cpu,
                peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        print(
            "endpoint",
            idx,
            j,
            diag["steps"],
            diag["relaxation_eV"],
            diag["wall_s"],
            flush=True,
        )
        states.append(state)
        points.append(diag)
    b, h, field, singles = ce_ct_mix.matrices(
        env.s, mf.get_hcore(), z, bath, o, w, states
    )
    ham, source = ce_ct_mix.common(b, h, field)
    energies = h.diagonal() - 0.5 * np.sum(field**2, axis=2).diagonal()
    mu = np.sqrt(2) * np.einsum("aiv,siv->sa", o.T @ env.position @ w, singles)
    if not (
        np.linalg.norm(energies - [x["energy_Ha"] for x in points]) < 1e-9
        and np.linalg.norm(mu - [x["dipole_au"] for x in points]) < 1e-9
    ):
        raise ArithmeticError("NOCI diagonal or transition mismatch")

    values, _, dipole = ce_displaced_vib.diagonalize(b, ham, mu)
    return dict(
        index=idx,
        constrained=bool(tag),
        q_bohr=q,
        ground=audit,
        polarization=info,
        metric=b.tolist(),
        ensemble_Ha=ham.tolist(),
        mu_au=mu.tolist(),
        adiabatic_f=(2 / 3 * values * np.sum(dipole**2, axis=1)).tolist(),
        frame_min_cos2=[pc, qc, vc],
        core_boundary_Ha=levels[7:9].tolist(),
        endpoints=points,
        comparison=compare(old, q, audit["energy_Ha"], values),
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _trial(folder, idx):
    try:
        return _point(folder, idx)
    except (ArithmeticError, ValueError) as err:
        tag, slot = divmod(idx, len(POINTS))
        return dict(
            index=idx, q_bohr=POINTS[slot], constrained=bool(tag), failure=str(err)
        )


def source(folder):
    src = ce_displaced.source(folder)
    prior = json.loads(ARCHIVE.read_bytes())["source"]
    if not (
        len(src["affinity"]) == 4
        and prior == dict(src, affinity=prior["affinity"], sha256=prior["sha256"])
    ):
        raise ValueError("different calculation source")
    src["sha256"].update(prior["sha256"])
    for path in [Path(__file__).resolve(), ARCHIVE]:
        src["sha256"][str(path.relative_to(ROOT))] = ce_structure.sha(path)
    for name, h in src["sha256"].items():
        if ce_structure.sha(ROOT / name) != h:
            raise ValueError("changed input")
    return src


def run(folder):
    start, cpu = perf_counter(), os.times()
    src = source(folder)
    load = [os.getloadavg()[0]]
    n = 2 * len(POINTS)
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(_trial, [folder] * n, range(n)))
    if src != source(folder):
        raise RuntimeError("changed source")
    load.append(os.getloadavg()[0])
    differences = []
    for i in range(len(POINTS)):
        a, b = rows[i], rows[i + len(POINTS)]
        if "failure" in a or "failure" in b:
            continue
        key = "scf_minus_quadratic_eV"
        diff = b["comparison"][key][3] - a["comparison"][key][3]
        differences.append(
            dict(
                q_bohr=a["q_bohr"],
                low_potential_error_bvs_minus_original_eV=diff,
                passed=abs(diff) < TOL_EV,
            )
        )
    return dict(
        source=src,
        results=rows,
        differences=differences,
        tolerance_eV=TOL_EV,
        passed=all(row.get("comparison", {}).get("passed", False) for row in rows)
        and all(x["passed"] for x in differences),
        load=load,
        load_ok=max(load) < 16,
        wall_s=perf_counter() - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
