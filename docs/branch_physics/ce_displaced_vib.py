"""Vibronic consequences of displaced orbital-optimized neutral CT states.

Compute the true signed many-electron overlap with q=0 before differencing
two-state operators. An alternative gauge uses the carried protected frame
to distinguish reoptimization from orbital transport. Both calculations
neglect the derivative couplings to the remaining electronic Hilbert space.
The external spring balances the central ground force as in ce_ct_vib.
All energies are Hartree unless explicitly labeled.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_ct_quad, ce_ct_vib, ce_displaced, ce_structure


def diagonalize(metric, h, mu):
    if not (
        metric.shape == h.shape == (2, 2)
        and mu.shape == (2, 3)
        and all(np.isrealobj(x) and np.isfinite(x).all() for x in (metric, h, mu))
        and max(np.linalg.norm(m - m.T) for m in (metric, h)) < 1e-10
        and np.linalg.eigvalsh(metric)[0] > 1e-10
    ):
        raise ValueError("invalid real two-state metric or Hamiltonian")
    e, c = eigh(h, metric)
    if not (
        0 < e[0] < e[1]
        and np.linalg.norm(h @ c - metric @ c * e) < 1e-10
        and np.linalg.norm(c.T @ metric @ c - np.eye(2)) < 1e-10
    ):
        raise ArithmeticError("invalid generalized eigenstates")
    d = c.T @ mu
    if not np.linalg.norm(d.T @ d - mu.T @ np.linalg.solve(metric, mu)) < 1e-10:
        raise ArithmeticError("lost transition amplitude")
    return e, c, d


def align(metric, h, mu, cross, center):
    """Quasi-diabatic parallel alignment, including the changing NOCI metric."""
    e, c, d = diagonalize(metric, h, mu)
    r = c.T @ cross @ center
    u, minimum = ce_ct_vib._polar(r)
    if not np.min(np.diag(r) ** 2) > 0.5:
        raise ArithmeticError("root interchange")
    t = c @ u
    return dict(
        hamiltonian_Ha=(t.T @ h @ t).tolist(),
        mu_au=(t.T @ mu).tolist(),
        adiabatic_eV=(HARTREE_EV * e).tolist(),
        adiabatic_f=(2 / 3 * e * np.sum(d**2, axis=1)).tolist(),
        coefficients=t.tolist(),
        cross=cross.tolist(),
        minimum_cos2=minimum,
        root_fidelity=(np.diag(r) ** 2).tolist(),
    )


def _observables(states):
    return tuple(np.asarray(states[k]) for k in ("metric", "ensemble_Ha", "mu_au"))


def _states(archive):
    return list(
        zip(archive["occ"], archive["particles"], archive["amplitudes"], strict=True)
    )


def overlaps(left, s, right):
    return np.array([[ce_displaced.overlap(s, a, b) for b in right] for a in left])


def load(folder, i):
    row = json.loads((folder / f"row{i}.json").read_bytes())
    tag, slot = divmod(i, len(ce_displaced.POINTS))
    path = folder / f"states{i}.npz"
    if not (
        row["index"] == i
        and row["constrained"] == bool(tag)
        and row["q_bohr"] == ce_displaced.POINTS[slot]
        and ce_structure.sha(path) == row["sha256"]
    ):
        raise ValueError("unpaired CT displacement")
    with np.load(path) as data:
        archive = dict(data)
    state = _states(archive)
    metric = overlaps(state, archive["s"], state)
    if not np.linalg.norm(metric - row["metric"]) < 1e-9:
        raise ArithmeticError("changing NOCI metric not reproduced")
    return row, state, archive


def _point(folder, i, center, c):
    row, state, f = load(folder, i)
    physical = f["cross"]
    # The protected alternative maps each *center* state to the displaced
    # occupied and virtual spaces before computing any pair overlap.
    transported = f["s"] @ f["mapper"]
    for name, s in (("physical", physical), ("transported", transported)):
        v = overlaps(state, s, center)
        row[name] = align(*_observables(row), v, c)
    return row


def derivatives(center, pair, step, mode):
    lo, hi = pair
    if (lo["q_bohr"], hi["q_bohr"]) != (-step, step) or any(
        p["constrained"] != center["constrained"] for p in pair
    ):
        raise ValueError("unmatched displacement or lattice")
    e, _, _ = diagonalize(*_observables(center))
    center_h = np.diag(e)
    a, b = [np.array(p[mode]["hamiltonian_Ha"]) for p in pair]
    lo_e, hi_e = [p["ground"]["energy_Ha"] for p in pair]
    e0 = center["ground"]["energy_Ha"]
    return dict(
        step_bohr=step,
        ground_curvature_Ha_bohr2=((hi_e - e0) + (lo_e - e0)) / step**2,
        ground_slope_Ha_bohr=(hi_e - lo_e) / (2 * step),
        slope_Ha_bohr=((b - a) / (2 * step)).tolist(),
        hessian_Ha_bohr2=(((b - center_h) + (a - center_h)) / step**2).tolist(),
        dipole_derivative=(
            np.subtract(hi[mode]["mu_au"], lo[mode]["mu_au"]) / (2 * step)
        ).tolist(),
    )


def sticks(e, mu, slope, hessian, k, mass, gradient, n):
    """Project q² before truncation and retain interference of μ and q μ'."""
    if not (
        gradient.shape == mu.shape == (2, 3)
        and np.isrealobj(gradient)
        and np.isfinite(gradient).all()
    ):
        raise ValueError("expected real E1 derivative")
    ref = ce_ct_quad.spectrum(e, mu, slope, k, mass, n, hessian)
    omega = np.sqrt(k / mass)
    scale = 1 / np.sqrt(2 * mass * omega)
    # Assemble diagonal, first and second oscillator sidebands directly.
    diagonal = np.diag(e) + np.arange(n)[:, None, None] * omega * np.eye(2)
    diagonal += 0.5 * scale**2 * (2 * np.arange(n)[:, None, None] + 1) * hessian
    op = np.zeros((n, 2, n, 2))
    ix = np.arange(n)
    op[ix, :, ix, :] = diagonal
    for shift, block in (
        (1, np.sqrt(ix[1:, None, None]) * scale * slope),
        (2, np.sqrt((ix[2:] * (ix[2:] - 1))[:, None, None]) * (scale**2 / 2) * hessian),
    ):
        i, j = ix[shift:], ix[:-shift]
        op[i, :, j, :] = op[j, :, i, :] = block
    h = op.reshape(2 * n, 2 * n)
    val, u = eigh(h)
    m0 = u[:2].T @ mu
    m1 = u[2:4].T @ (scale * gradient)
    amp = m0 + m1
    weight = 2 * val / 3
    condon = weight * np.sum(m0**2, axis=1)
    interference = weight * 2 * np.sum(m0 * m1, axis=1)
    intensity = weight * np.sum(amp**2, axis=1)
    start = np.vstack((mu, scale * gradient))
    closure = np.linalg.norm(amp.T @ amp - start.T @ start)
    first = 2 / 3 * np.vdot(start, h[:4, :4] @ start)
    if not (
        np.max(abs(val * HARTREE_EV - ref["energy_eV"])) < 1e-8
        and np.max(abs(condon - ref["oscillator_strength"])) < 1e-10
        and closure < 1e-10
        and abs(intensity.sum() - first) < 1e-10
    ):
        raise ArithmeticError("inconsistent vibration or dipole strength")
    return dict(
        n=n,
        energy_eV=ref["energy_eV"],
        condon_f=ref["oscillator_strength"],
        total_force_eigenvalues_Ha_bohr2=ref["total_force_eigenvalues_Ha_bohr2"],
        lower_electronic_weight=ref["lower_electronic_weight"],
        linear_dipole_f=intensity.tolist(),
        interference_f=interference.tolist(),
        condon_sum_f=ref["sum_f"],
        linear_dipole_sum_f=float(first),
        q_rms_bohr=float(scale),
        dipole_closure_au2=float(closure),
    )


def _sticks(center, derivative, mass, n):
    e, _, d = diagonalize(*_observables(center))
    return sticks(
        e,
        d,
        np.array(derivative["slope_Ha_bohr"]),
        np.array(derivative["hessian_Ha_bohr2"]),
        derivative["ground_curvature_Ha_bohr2"],
        mass,
        np.array(derivative["dipole_derivative"]),
        n,
    )


def panel(center, points, mode, mass):
    ds = [
        derivatives(center, points[2 * i : 2 * i + 2], step, mode)
        for i, step in enumerate(ce_ct_vib.STEPS)
    ]
    err = {
        key: float(
            np.linalg.norm(np.subtract(ds[0][key], ds[1][key]))
            / np.linalg.norm(ds[1][key])
        )
        for key in (
            "ground_curvature_Ha_bohr2",
            "slope_Ha_bohr",
            "hessian_Ha_bohr2",
            "dipole_derivative",
        )
    }
    # Preserve both steps as diagnostics even when a displacement fails the
    # predeclared derivative gate. Spectral stability cannot replace that test.
    passed = all(0 <= v < 1e-3 for v in err.values())
    coarse = _sticks(center, ds[0], mass, 256)
    prior = _sticks(center, ds[-1], mass, 192)
    final = _sticks(center, ds[-1], mass, 256)
    difference = {}
    step_difference = {}
    for key, tol in (
        ("energy_eV", 1e-8),
        ("condon_f", 1e-10),
        ("linear_dipole_f", 1e-10),
    ):
        difference[key] = float(
            np.max(abs(np.subtract(final[key][:12], prior[key][:12])))
        )
        step_difference[key] = float(
            np.max(abs(np.subtract(final[key][:12], coarse[key][:12])))
        )
        if not difference[key] < tol:
            raise ArithmeticError("insufficient oscillator basis")
    return dict(
        derivatives=ds,
        step_relative_error=err,
        step_converged=passed,
        step_first12_errors=step_difference,
        cutoff_error=difference,
        sticks=final,
    )


def _case(folder, tag):
    parent = json.loads(Path(ce_ct_vib.__file__).with_suffix(".json").read_bytes())[
        "results"
    ][tag]
    mass = parent["mass_me"]
    begin = tag * len(ce_displaced.POINTS)
    end = begin + len(ce_displaced.POINTS) - 1
    center, state, _ = load(folder, end)
    e, c, mu = diagonalize(*_observables(center))
    vertical = e * HARTREE_EV
    if not (
        center["constrained"] == parent["constrained"]
        and np.max(abs(vertical - parent["vertical_eV"])) < 1e-6
    ):
        raise ArithmeticError(f"changed central states {vertical}")
    points = [_point(folder, i, state, c) for i in range(begin, end)]
    return dict(
        constrained=bool(tag),
        center=center,
        vertical_eV=vertical.tolist(),
        dipole_au=mu.tolist(),
        mass_me=mass,
        points=points,
        physical=panel(center, points, "physical", mass),
        transported=panel(center, points, "transported", mass),
    )


def run(parent, folder):
    t, cpu = perf_counter(), process_time()
    timing = json.loads((folder / "timing.json").read_bytes())
    source = timing.pop("source")
    observed = ce_displaced.source(parent)
    if not (
        len(observed["affinity"]) == 1
        and len(source["affinity"]) == 4
        and source == dict(observed, affinity=source["affinity"])
        and source == json.loads((folder / "source.json").read_bytes())
    ):
        raise ValueError("different calculation or state source")
    timing["reduction_affinity"] = observed["affinity"]
    path = Path(__file__).resolve()
    source["sha256"][str(path.relative_to(ce_displaced.ROOT))] = ce_structure.sha(path)
    results = [_case(folder, i) for i in range(2)]
    prior = json.loads((parent / "ct_transport.json").read_bytes())
    timing.update(reduction_s=perf_counter() - t, reduction_cpu_s=process_time() - cpu)
    return dict(
        source=source,
        results=results,
        timing=timing,
        onset_eV=prior["onset_eV"],
        observation=prior["observation"],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
