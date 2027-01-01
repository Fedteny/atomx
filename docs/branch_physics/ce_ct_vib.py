"""Quantized local CeO8 breathing coordinate in the two-state NOCI span.

All eight first-shell oxygens move radially by the same distance in bohr.
This is a clamped local coordinate, not a periodic phonon. The embedded
RHF curvature fixes its force constant. A common external force balances
the residual gradient at each supplied geometry and cancels in the gap.
The bond-valence constraint generated one geometry, but is released for
this motion. The two electronic frames are transported with the occupied
and virtual RHF spaces, not reoptimized. Retain the entire derivative of
the two-state matrix, including the off-diagonal vibronic coupling.
Bare length E1, Condon, T=0, no envelope broadening or fitted force.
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
from scipy.constants import physical_constants
from scipy.linalg import eigh

from atomx.constants import ELECTRON_MASS_KG, HARTREE_EV
from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_compensation,
    ce_ct_mix,
    ce_ct_states,
    ce_defect,
    ce_environment,
    ce_joint,
    ce_orbital,
    ce_structure,
    ce_valence,
)

STEPS = (0.01, 0.005)


def _polar(a):
    u, s, v = np.linalg.svd(a, full_matrices=False)
    if s[-1] ** 2 <= 0.5 or s[0] > 1 + 1e-9:
        raise ValueError("lost common orbital frame")
    return u @ v, float(s[-1] ** 2)


def _shift(shape, q):
    new = shape[4].copy()
    new[:8] += q * new[:8] / np.linalg.norm(new[:8], axis=1)[:, None]
    return (*shape[:4], new, shape[5])


def _reference(shape, index, lattice, seed):
    from pyscf import scf

    _, mol, boundary = ce_compensation.region(shape, index, "Mg", "def2-svp")
    ext, point = ce_compensation._core(mol, boundary)
    potential = lattice.potential_matrix(mol) - ext
    nuclei = lattice.at(mol.atom_coords()) + point
    mf = scf.RHF(mol).density_fit(auxbasis=ce_joint.AUXILIARIES[1])
    h = mf.get_hcore() - potential
    enuc = mol.energy_nuc() + mol.atom_charges() @ nuclei
    mf.get_hcore = lambda *args: h
    mf.energy_nuc = lambda: enuc
    mf.chkfile = None
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel(dm0=seed)
    if not mf.converged:
        raise ArithmeticError("bare displaced SCF failed")
    return ce_compensation._stationary(mf, boundary, shape, 0.75)


def _point(source, shape, index, lattice, mol0, q, metric):
    from pyscf import gto

    start = perf_counter()
    trial = _shift(shape, q)
    g, v = source["ground"], source["vir"]
    mf, bath, info = _reference(trial, index, lattice, 2 * g @ g.T)
    audit = ce_joint._audit(mf, ce_joint.AUXILIARIES[1])
    if audit["electrons"] != 106 or info["oxygen_count"] != 162:
        raise ValueError("changed embedded space")
    cross = gto.intor_cross("int1e_ovlp", mf.mol, mol0)
    n = g.shape[1]
    o, w = mf.mo_coeff[:, :n], mf.mo_coeff[:, n:]
    u, so = _polar(o.T @ cross @ g)
    r, sv = _polar(w.T @ cross @ v)
    o, w = o @ u, w @ r
    mapper = (o @ g.T + w @ v.T) @ source["s"]
    z, _ = ce_orbital._factor(mf)
    states = list(
        zip(
            mapper @ source["occ"][:2],
            mapper @ source["particles"][:2],
            source["amplitudes"][:2],
            strict=True,
        )
    )
    b, h, field, _ = ce_ct_mix.matrices(
        mf.get_ovlp(), mf.get_hcore(), z, bath, o, w, states
    )
    err = np.linalg.norm(b - metric)
    if not err < 1e-9:
        raise ArithmeticError("NOCI overlap changes in parallel transport")
    ham, pol = ce_ct_mix.common(b, h, field)
    print("displaced", q, audit["energy_Ha"], perf_counter() - start, flush=True)
    return dict(
        q_bohr=q,
        ground=audit,
        polarization=info,
        occupied_min_cos2=so,
        virtual_min_cos2=sv,
        metric_error=float(err),
        hamiltonian_Ha=ham.tolist(),
        ensemble_norm=float(np.linalg.norm(pol)),
        wall_s=perf_counter() - start,
    )


def _mass():
    from pyscf.data import elements

    return (
        8
        * elements.MASSES[8]
        * physical_constants["atomic mass constant"][0]
        / ELECTRON_MASS_KG
    )


def spectrum(vertical, mu, slope, curvature, mass, n):
    """Two electronic levels and n number states with common curvature."""
    if not (
        vertical.shape == (2,)
        and mu.shape == (2, 3)
        and slope.shape == (2, 2)
        and all(np.isrealobj(a) and np.isfinite(a).all() for a in (vertical, mu, slope))
        and np.allclose(slope, slope.T, rtol=0, atol=1e-11)
        and curvature > 0
        and mass > 0
        and np.isfinite(curvature + mass)
        and type(n) is int
        and 2 <= n <= 256
    ):
        raise ValueError("invalid two-state breathing mode")
    omega = np.sqrt(curvature / mass)
    q = np.diag(np.sqrt(np.arange(1, n) / (2 * mass * omega)), 1)
    h = np.diag((omega * np.arange(n)[:, None] + vertical).ravel()) + np.kron(
        q + q.T, slope
    )
    energies, c = eigh(h)
    if energies[0] <= 0:
        raise ArithmeticError("unstable vibronic model")
    amp = c[:2].T @ mu
    strength = 2 * energies * np.sum(amp**2, axis=1) / 3
    total = 2 * vertical @ np.sum(mu**2, axis=1) / 3
    closure = np.linalg.norm(amp.T @ amp - mu.T @ mu)
    if not (closure < 1e-10 and abs(sum(strength) - total) < 1e-10):
        raise ArithmeticError("incomplete Condon strength")
    weights = np.sum(c.reshape(n, 2, -1) ** 2, axis=0)
    return dict(
        omega_eV=float(omega * HARTREE_EV),
        zero_point_rms_bohr=float(1 / np.sqrt(2 * mass * omega)),
        diagonal_stabilization_eV=(
            np.diag(slope) ** 2 / (2 * curvature) * HARTREE_EV
        ).tolist(),
        n=n,
        energy_eV=(energies * HARTREE_EV).tolist(),
        oscillator_strength=strength.tolist(),
        lower_electronic_weight=weights[0].tolist(),
        sum_f=float(total),
        closure_au2=float(closure),
        ground_vibronic_tail_norm2=float(c[-2:, 0] @ c[-2:, 0]),
    )


def _case(folder, row, ct):
    t, cpu = perf_counter(), process_time()
    constrained = row["constrained"]
    path = folder / f"ct{int(constrained)}.npz"
    if ce_structure.sha(path) != row["sha256"] or constrained != ct["constrained"]:
        raise ValueError("different parent")
    with np.load(path) as f:
        source = {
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
    if constrained:
        data = ce_valence.checked(
            json.loads(Path(ce_valence.__file__).with_suffix(".json").read_bytes())
        )
    shape, site = ce_defect.lattice(data, "octahedral")
    index = site["site_index"]
    _, mol0, _ = ce_compensation.region(shape, index, "Mg", "def2-svp")
    if not np.allclose(
        mol0.atom_coords(), source["coordinates_bohr"], atol=1e-12, rtol=0
    ):
        raise ValueError("different starting sites")
    cell, sites, charges, old = shape[:4]
    lattice = ewald(
        [cell] * 3,
        sites,
        charges,
        np.vstack((np.zeros(3), old)),
        *ce_environment._EWALD,
    )
    panel = ct["panels"][0]
    metric = np.array(panel["metric"])
    roots = panel["ensemble"]["roots"]
    rotation = np.array([x["coefficients"] for x in roots]).T
    mu = np.array([x["mu_au"] for x in roots])
    vertical = np.array([x["energy_eV"] for x in roots]) / HARTREE_EV
    ground = row["environment"]["stationary"]
    e0 = ground["energy_Ha"]
    checks = []
    for step in STEPS:
        minus, plus = [
            _point(source, shape, index, lattice, mol0, q, metric)
            for q in (-step, step)
        ]
        if any(
            x["ground"]["basis_sha256"] != ground["basis_sha256"] for x in (minus, plus)
        ):
            raise ValueError("changed basis")
        lo, hi = [r["ground"]["energy_Ha"] for r in (minus, plus)]
        curvature = ((lo - e0) + (hi - e0)) / step**2
        gradient = (hi - lo) / (2 * step)
        dh = np.subtract(plus["hamiltonian_Ha"], minus["hamiltonian_Ha"]) / (2 * step)
        slope = rotation.T @ dh @ rotation
        checks.append(
            dict(
                points=[minus, plus],
                curvature_Ha_bohr2=curvature,
                ground_gradient_Ha_bohr=gradient,
                slope_Ha_bohr=slope.tolist(),
            )
        )
    coarse = checks[0]
    kerr = abs(coarse["curvature_Ha_bohr2"] - curvature) / curvature
    gerr = np.linalg.norm(coarse["slope_Ha_bohr"] - slope) / np.linalg.norm(slope)
    if not (curvature > 0 and kerr < 1e-3 and gerr < 1e-3):
        raise ArithmeticError(
            f"unresolved slope or curvature {curvature} {gerr} {kerr}"
        )
    mass = _mass()
    previous = spectrum(vertical, mu, slope, curvature, mass, 64)
    resolved = spectrum(vertical, mu, slope, curvature, mass, 128)
    differences = {
        k: float(np.max(abs(np.subtract(previous[k][:12], resolved[k][:12]))))
        for k in ("energy_eV", "oscillator_strength")
    }
    if not (
        differences["energy_eV"] < 1e-8 and differences["oscillator_strength"] < 1e-10
    ):
        raise ArithmeticError("unresolved lowest vibronic bands")
    return dict(
        constrained=constrained,
        mass_me=float(mass),
        checks=checks,
        slope_relative_error=float(gerr),
        curvature_relative_error=float(kerr),
        vertical_eV=(vertical * HARTREE_EV).tolist(),
        cutoff_errors=differences,
        sticks=resolved,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def source(folder):
    paths = [
        Path(__file__).resolve(),
        Path(ce_ct_mix.__file__).resolve(),
        Path(ce_valence.__file__).with_suffix(".json"),
    ]
    sha = {
        str(p.resolve().relative_to(ce_ct_states.ROOT)): ce_structure.sha(p)
        for p in paths
    }
    sha["docs/branch_physics/ce_ct_mix.json"] = ce_structure.sha(folder / "ct_mix.json")
    return sha


def run(folder):
    src = source(folder)
    states = ce_ct_mix.load_states(folder)
    mixed = json.loads((folder / "ct_mix.json").read_bytes())
    if mixed["sha256"] != ce_ct_mix.source(folder):
        raise ValueError("changed interaction parent")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(
            pool.map(_case, [folder] * 2, states["results"], mixed["results"])
        )
    if src != source(folder):
        raise RuntimeError("source changed")
    load.append(os.getloadavg()[0])
    return dict(
        sha256=src,
        results=results,
        onset_eV=mixed["onset_eV"],
        observation=mixed["observation"],
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
