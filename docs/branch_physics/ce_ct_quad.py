"""Quadratic clamped-cage sensitivity of the two-state Ce(IV) CT spectrum.

The derivative of the excited-space gap comes from the same transported
states as in ce_ct_vib. Its second derivative adds to the common RHF
spring constant. Ground zero-point energy is subtracted from all lines.
No equilibrium-geometry optimization, kinetic derivative coupling, or
experimental envelope is inferred. All inputs to spectrum are in a.u.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import eigh

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_ct_mix, ce_ct_states, ce_ct_vib, ce_structure


def spectrum(vertical, mu, slope, curvature, mass, n, second):
    """Use n common ground oscillator functions per electronic level."""
    if not (
        vertical.shape == (2,)
        and mu.shape == (2, 3)
        and slope.shape == second.shape == (2, 2)
        and all(
            np.isrealobj(a) and np.isfinite(a).all()
            for a in (vertical, mu, slope, second)
        )
        and all(np.allclose(a, a.T, rtol=0, atol=1e-11) for a in (slope, second))
        and curvature > 0
        and mass > 0
        and np.isfinite(curvature + mass)
        and type(n) is int
        and 3 <= n <= 256
    ):
        raise ValueError("invalid two-state Hessian")
    k = np.linalg.eigvalsh(second) + curvature
    if k[0] <= 0:
        raise ValueError("unbound quadratic model")
    omega = np.sqrt(curvature / mass)
    q2mean = 1 / (2 * mass * omega)
    ladder = np.diag(np.sqrt(np.arange(1, n + 1) * q2mean), 1)
    x = ladder + ladder.T
    # Project x^2 after multiplication. The last state couples to |n>.
    h = np.diag((omega * np.arange(n)[:, None] + vertical).ravel())
    h += np.kron(x[:n, :n], slope) + 0.5 * np.kron((x @ x)[:n, :n], second)
    energies, c = eigh(h)
    if energies[0] <= 0:
        raise ArithmeticError("nonpositive transition energy")
    amp = c[:2].T @ mu
    strength = 2 * energies * np.sum(amp**2, axis=1) / 3
    moment = np.vdot(mu, (np.diag(vertical) + 0.5 * q2mean * second) @ mu)
    closure = np.linalg.norm(amp.T @ amp - mu.T @ mu)
    if not (closure < 1e-10 and abs(strength.sum() - 2 * moment / 3) < 1e-10):
        raise ArithmeticError("incomplete Condon strength")
    return dict(
        n=n,
        energy_eV=(energies * HARTREE_EV).tolist(),
        oscillator_strength=strength.tolist(),
        lower_electronic_weight=np.sum(c[::2] ** 2, axis=0).tolist(),
        sum_f=float(2 * moment / 3),
        closure_au2=float(closure),
        total_force_eigenvalues_Ha_bohr2=k.tolist(),
        ground_vibronic_tail_norm2=float(c[-2:, 0] @ c[-2:, 0]),
    )


def _case(row, ct):
    if row["constrained"] != ct["constrained"]:
        raise ValueError("unmatched CT geometry")
    panel = ct["panels"][0]["ensemble"]
    center = np.array(panel["hamiltonian_Ha"])
    rotation = np.array([r["coefficients"] for r in panel["roots"]]).T
    vertical = np.array(row["vertical_eV"]) / HARTREE_EV
    if not np.allclose(
        rotation.T @ center @ rotation, np.diag(vertical), atol=1e-10, rtol=0
    ):
        raise ValueError("different central Hamiltonian")
    mu = np.array([r["mu_au"] for r in panel["roots"]])
    mass = row["mass_me"]
    derivatives = []
    for step, check in zip(ce_ct_vib.STEPS, row["checks"], strict=True):
        lo, hi = check["points"]
        if (lo["q_bohr"], hi["q_bohr"]) != (-step, step):
            raise ValueError("different displacement")
        curvature = check["curvature_Ha_bohr2"]
        slope = np.array(check["slope_Ha_bohr"])
        change = np.add(lo["hamiltonian_Ha"], hi["hamiltonian_Ha"]) - 2 * center
        second = rotation.T @ change @ rotation / step**2
        derivatives.append(second.tolist())
    error = np.linalg.norm(derivatives[0] - second) / np.linalg.norm(second)
    if not error < 1e-3:
        raise ArithmeticError("unresolved second derivative")
    previous = spectrum(vertical, mu, slope, curvature, mass, 192, second)
    sticks = spectrum(vertical, mu, slope, curvature, mass, 256, second)
    differences = {
        k: float(np.max(abs(np.subtract(previous[k][:12], sticks[k][:12]))))
        for k in ("energy_eV", "oscillator_strength")
    }
    if not (
        differences["energy_eV"] < 1e-8 and differences["oscillator_strength"] < 1e-10
    ):
        raise ArithmeticError("unresolved quadratic sticks")
    return dict(
        constrained=row["constrained"],
        gap_hessians_Ha_bohr2=derivatives,
        relative_error=float(error),
        cutoff_errors=differences,
        sticks=sticks,
    )


def source(folder):
    p = Path(__file__).resolve()
    return {
        str(p.relative_to(ce_ct_states.ROOT)): ce_structure.sha(p),
        **{
            f"docs/branch_physics/ce_ct_{k}.json": ce_structure.sha(
                folder / f"ct_{k}.json"
            )
            for k in ("mix", "vib")
        },
    }


def run(folder):
    t, cpu = perf_counter(), process_time()
    load = [os.getloadavg()[0]]
    src = source(folder)
    vib = json.loads((folder / "ct_vib.json").read_bytes())
    mix = json.loads((folder / "ct_mix.json").read_bytes())
    ce_ct_mix.load_states(folder)
    if vib["sha256"] != ce_ct_vib.source(folder) or mix["sha256"] != ce_ct_mix.source(
        folder
    ):
        raise ValueError("changed interaction or vibrational parent")
    results = [_case(a, b) for a, b in zip(vib["results"], mix["results"], strict=True)]
    if src != source(folder):
        raise RuntimeError("source changed")
    load.append(os.getloadavg()[0])
    return dict(
        sha256=src,
        results=results,
        observation=mix["observation"],
        onset_eV=mix["onset_eV"],
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
