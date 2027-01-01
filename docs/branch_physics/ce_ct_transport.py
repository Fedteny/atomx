"""Fixed-subspace control for the clamped two-state vibronic experiment.

Separate the eight O 1s orbitals by the deep spectral gap of the physical
ground Fock operator at each geometry. Retain all amplitudes, including
core excitations. Only the orientation of the occupied frame changes.
The electronic states still have no orbital reoptimization away from the
central point. Electronic derivative terms in nuclear kinetic energy,
other modes and non-Condon dipoles are not included.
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

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_compensation,
    ce_ct_mix,
    ce_ct_quad,
    ce_ct_states,
    ce_ct_vib,
    ce_defect,
    ce_environment,
    ce_joint,
    ce_orbital,
    ce_structure,
    ce_valence,
)


def _deep(fock):
    """Cage O 1s spectral projector. Reject a changed deep shell count."""
    e, u = np.linalg.eigh(fock)
    if not e[7] < -16 < e[8]:
        raise ValueError("unresolved cage core")
    return u, e


def _central(source):
    g, h, z = source["ground"], source["h"], source["z"]
    zg = z @ g
    b = g.T @ zg.transpose(1, 0, 2)
    j = np.einsum("qij,qkk->ij", b, b)
    k = np.einsum("qik,qkj->ij", b, b)
    return _deep(g.T @ h @ g + 2 * j - k)


def protect(cross, left, right):
    """Polar alignment in two complete spectral subspaces, in source order."""
    block = left.T @ cross @ right
    p, pc = ce_ct_vib._polar(block[:8, :8])
    q, qc = ce_ct_vib._polar(block[8:, 8:])
    rot = left[:, :8] @ p @ right[:, :8].T + left[:, 8:] @ q @ right[:, 8:].T
    return rot, pc, qc


def _case(folder, row, ct, old):
    from pyscf import gto

    t, cpu = perf_counter(), process_time()
    constrained = row["constrained"]
    path = folder / f"ct{int(constrained)}.npz"
    if (
        ce_structure.sha(path) != row["sha256"]
        or constrained != ct["constrained"]
        or constrained != old["constrained"]
    ):
        raise ValueError("different state parent")
    with np.load(path) as f:
        origin, energies = _central(f)
        src = {
            k: f[k]
            for k in (
                "ground",
                "vir",
                "s",
                "coordinates_bohr",
                "occ",
                "particles",
                "amplitudes",
            )
        }
    data = json.loads(ce_defect.FILE.read_bytes())
    if constrained:
        data = ce_valence.checked(
            json.loads(Path(ce_valence.__file__).with_suffix(".json").read_bytes())
        )
    shape, site = ce_defect.lattice(data, "octahedral")
    index = site["site_index"]
    _, mol, _ = ce_compensation.region(shape, index, "Mg", "def2-svp")
    if not np.allclose(mol.atom_coords(), src["coordinates_bohr"], atol=1e-12, rtol=0):
        raise ValueError("different starting geometry")
    cell, sites, charges, exclusions = shape[:4]
    lattice = ewald(
        [cell] * 3,
        sites,
        charges,
        np.vstack((np.zeros(3), exclusions)),
        *ce_environment._EWALD,
    )
    panel = ct["panels"][0]
    roots = panel["ensemble"]["roots"]
    rotation = np.array([r["coefficients"] for r in roots]).T
    mu = np.array([r["mu_au"] for r in roots])
    g, v = src["ground"], src["vir"]
    n = g.shape[1]
    checks = []
    for step, check in zip(ce_ct_vib.STEPS, old["checks"], strict=True):
        points = []
        for q, baseline in zip((-step, step), check["points"], strict=True):
            tt = perf_counter()
            trial = ce_ct_vib._shift(shape, q)
            mf, bath, info = ce_ct_vib._reference(trial, index, lattice, 2 * g @ g.T)
            audit = ce_joint._audit(mf, ce_joint.AUXILIARIES[1])
            if not (
                baseline["q_bohr"] == q
                and audit["electrons"] == 106
                and info["oxygen_count"] == 162
                and audit["basis_sha256"] == baseline["ground"]["basis_sha256"]
                and abs(audit["energy_Ha"] - baseline["ground"]["energy_Ha"]) < 1e-9
            ):
                raise ValueError("different ground")
            cross = gto.intor_cross("int1e_ovlp", mf.mol, mol)
            o, w = mf.mo_coeff[:, :n], mf.mo_coeff[:, n:]
            target, e = _deep(o.T @ mf.get_fock() @ o)
            m = o.T @ cross @ g
            u, pc, qc = protect(m, target, origin)
            unrestricted, _ = ce_ct_vib._polar(m)
            r, vc = ce_ct_vib._polar(w.T @ cross @ v)
            # Evaluate the core-hole admixture in each signed transition.
            # Frobenius norm sums all particle directions coherently per hole.
            holes = g.T @ src["s"] @ src["occ"][:2] @ src["amplitudes"][:2]
            mixing = [
                np.linalg.norm(target[:, :8].T @ a @ holes, axis=(1, 2)).tolist()
                for a in (unrestricted, u)
            ]
            o, w = o @ u, w @ r
            mapper = (o @ g.T + w @ v.T) @ src["s"]
            z, _ = ce_orbital._factor(mf)
            states = list(
                zip(
                    mapper @ src["occ"][:2],
                    mapper @ src["particles"][:2],
                    src["amplitudes"][:2],
                    strict=True,
                )
            )
            b, h, field, _ = ce_ct_mix.matrices(
                mf.get_ovlp(), mf.get_hcore(), z, bath, o, w, states
            )
            err = np.linalg.norm(b - panel["metric"])
            if not err < 1e-9:
                raise ArithmeticError("changed NOCI metric")
            ham, _ = ce_ct_mix.common(b, h, field)
            points.append(
                dict(
                    q_bohr=q,
                    ground=audit,
                    polarization=info,
                    core_boundary_Ha=e[7:9].tolist(),
                    core_min_cos2=pc,
                    outer_min_cos2=qc,
                    virtual_min_cos2=vc,
                    core_hole_norm_full=mixing[0],
                    core_hole_norm_blocks=mixing[1],
                    metric_error=float(err),
                    hamiltonian_Ha=ham.tolist(),
                    wall_s=perf_counter() - tt,
                )
            )
            print(constrained, q, mixing, perf_counter() - tt, flush=True)
            del z, mf, bath
        dh = np.subtract(points[1]["hamiltonian_Ha"], points[0]["hamiltonian_Ha"]) / (
            2 * step
        )
        slope = rotation.T @ dh @ rotation
        # Reuse precisely the baseline ground spring. The SCF matched above.
        curvature = check["curvature_Ha_bohr2"]
        checks.append(
            dict(
                points=points,
                curvature_Ha_bohr2=curvature,
                slope_Ha_bohr=slope.tolist(),
            )
        )
    slope_error = np.linalg.norm(checks[0]["slope_Ha_bohr"] - slope) / np.linalg.norm(
        slope
    )
    if not slope_error < 1e-3:
        raise ArithmeticError("unresolved slope")
    inputs = dict(
        constrained=constrained,
        mass_me=old["mass_me"],
        vertical_eV=old["vertical_eV"],
        checks=checks,
    )
    quad = ce_ct_quad._case(inputs, ct)
    linear = ce_ct_vib.spectrum(
        np.array(old["vertical_eV"]) / HARTREE_EV,
        mu,
        slope,
        curvature,
        old["mass_me"],
        128,
    )
    return dict(
        **inputs,
        core_boundary_Ha=energies[7:9].tolist(),
        slope_relative_error=float(slope_error),
        linear=linear,
        quadratic=quad,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def source(folder):
    p = Path(__file__).resolve()
    return {
        str(p.relative_to(ce_ct_states.ROOT)): ce_structure.sha(p),
        **ce_ct_quad.source(folder),
        "docs/branch_physics/ce_ct_quad.json": ce_structure.sha(
            folder / "ct_quad.json"
        ),
    }


def run(folder):
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    src = source(folder)
    states = ce_ct_mix.load_states(folder)
    mix, vib, quad = [
        json.loads((folder / f"ct_{k}.json").read_bytes())
        for k in ("mix", "vib", "quad")
    ]
    if not (
        mix["sha256"] == ce_ct_mix.source(folder)
        and vib["sha256"] == ce_ct_vib.source(folder)
        and quad["sha256"] == ce_ct_quad.source(folder)
    ):
        raise ValueError("changed interaction or vibrational parent")
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(
            pool.map(
                _case, [folder] * 2, states["results"], mix["results"], vib["results"]
            )
        )
    if src != source(folder):
        raise RuntimeError("source changed")
    load.append(os.getloadavg()[0])
    return dict(
        sha256=src,
        results=results,
        observation=mix["observation"],
        onset_eV=mix["onset_eV"],
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
