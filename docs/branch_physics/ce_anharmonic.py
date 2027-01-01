"""Local Ce(IV) breathing spectra in a common external force.

Determine the ground quartic from the central 0, ±h, ±2h stencil alone,
before reading large-displacement controls. Never quantize an unconfined
polynomial extrapolation. Bound the local curvatures on finite intervals
and solve both electronic surfaces and the initial vibrational ground
state with identical Dirichlet walls and sine DVR kinetic energy.

The ground external force, mass, quadratic electronic gap matrix and
linear dipole are fixed to the archived calculation. Bare E1 at T=0.
No fit to held-out displacements or experimental data.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.fft import dst
from scipy.linalg import eigh
from scipy.optimize import brentq

from atomx.constants import HARTREE_EV
from docs.branch_physics import ce_displaced_tail as tail
from docs.branch_physics import ce_structure

CTRL = Path(tail.__file__).with_suffix(".json")
BOXES = (0.40, 0.50, 0.60)
SIZES = (128, 192, 256)
TOL = dict(energy_eV=1e-8, condon_f=1e-10, linear_dipole_f=1e-10)


def coefficients(case):
    """Constant term is the center energy, linear term includes the fixed force."""
    d = case["physical"]["derivatives"][-1]
    points = case["points"]
    x = np.array([r["q_bohr"] for r in points])
    h = d["step_bohr"]
    if h <= 0 or not np.array_equal(x, h * np.array([-2, 2, -1, 1])):
        raise ValueError("expected central five-point stencil")
    y = (
        np.array([r["ground"]["energy_Ha"] for r in points])
        - case["center"]["ground"]["energy_Ha"]
    )
    a = np.linalg.solve(np.vander(x / h, 5, increasing=True)[:, 1:], y)
    c = a / h ** np.arange(1, 5)
    c[0] -= d["ground_slope_Ha_bohr"]
    return np.r_[0.0, c]


def _operators(case):
    d = case["physical"]["derivatives"][-1]
    v = np.diag(np.asarray(case["vertical_eV"]) / HARTREE_EV)
    a, b = [np.asarray(d[k]) for k in ("slope_Ha_bohr", "hessian_Ha_bohr2")]
    if any(np.linalg.norm(t - t.T) > 1e-10 for t in (a, b)):
        raise ValueError("non-Hermitian electronic derivatives")
    return v, (a + a.T) / 2, (b + b.T) / 2


def stability(case, c, L):
    """Sufficient convexity bounds, accounting for the rotating electronic root."""
    v, a, b = _operators(case)
    # Eigenvalue separation is at least the absolute diagonal separation.
    gap = (
        v[1, 1]
        - v[0, 0]
        - abs(a[1, 1] - a[0, 0]) * L
        + 0.5 * L**2 * min(0.0, b[1, 1] - b[0, 0])
    )
    ground = 2 * c[2] - 6 * abs(c[3]) * L + 12 * min(c[4], 0) * L**2
    # Off-diagonal element of H' in any real orthonormal eigenbasis is
    # bounded by ||traceless(H')||_2. Its maximum is at an endpoint.
    mixing = max(
        ((m[1, 1] - m[0, 0]) / 2) ** 2 + m[0, 1] ** 2 for m in (a - L * b, a + L * b)
    )
    if not gap > 0:
        raise ArithmeticError("no electronic gap bound")
    low = ground + np.linalg.eigvalsh(b)[0] - 2 * mixing / gap
    if not (low > 0 and ground > 0):
        raise ArithmeticError("unverified local convexity")
    p = np.polynomial.Polynomial(c)

    def force(q):
        _, u = np.linalg.eigh(v + q * a + 0.5 * q * q * b)
        return p.deriv()(q) + u[:, 0] @ (a + q * b) @ u[:, 0]

    return dict(
        ground_curvature_floor_Ha_bohr2=float(ground),
        low_curvature_floor_Ha_bohr2=float(low),
        gap_floor_Ha=float(gap),
        ground_min_bohr=brentq(p.deriv(), -L, L),
        low_min_bohr=brentq(force, -L, L),
    )


def solve(case, c, L, n):
    """Discrete wavefunctions include the common square-root quadrature weight."""
    mass = case["mass_me"]
    if not (L > 0 and mass > 0 and n >= 12):
        raise ValueError("invalid oscillator")
    q = np.linspace(-L, L, n + 2)[1:-1]
    p = np.polynomial.polynomial.polyval(q, c)
    transform = dst(np.eye(n), type=1, norm="ortho")
    kin = (np.arange(1, n + 1) * np.pi / (2 * L)) ** 2 / (2 * mass)
    g = (transform * kin) @ transform.T + np.diag(p)
    values, vec = eigh(g)
    zpe = values[0]
    psi = vec[:, 0]
    v, a, b = _operators(case)
    H = np.kron(g - zpe * np.eye(n), np.eye(2))
    section = H.reshape(n, 2, n, 2)
    ix = np.arange(n)
    x = q[:, None, None]
    section[ix, :, ix, :] += v + x * a + 0.5 * x * x * b
    eig, u = eigh(H)
    d = case["physical"]["derivatives"][-1]
    m0 = psi[:, None, None] * np.asarray(case["dipole_au"])
    m1 = psi[:, None, None] * x * np.asarray(d["dipole_derivative"])
    mu = (m0 + m1).reshape(2 * n, 3)
    amp = u.T @ mu
    bare = u.T @ m0.reshape(2 * n, 3)

    def strength(amp):
        return 2 * eig / 3 * np.sum(amp**2, axis=1)

    f = strength(amp)
    closure = np.linalg.norm(amp.T @ amp - mu.T @ mu)
    first = (2 / 3) * np.vdot(mu, H @ mu)
    if not (eig[0] > 0 and closure < 1e-10 and abs(first - f.sum()) < 1e-10):
        raise ArithmeticError("incomplete local E1 spectrum")
    w = u.reshape(n, 2, 2 * n) ** 2
    return dict(
        n=n,
        L_bohr=L,
        zpe_eV=float(zpe * HARTREE_EV),
        ground_mean_bohr=float(q @ (psi**2)),
        first_mean_bohr=float(q @ w[:, :, 0].sum(axis=1)),
        energy_eV=(eig * HARTREE_EV).tolist(),
        lower_electronic_weight=w[:, 0].sum(axis=0).tolist(),
        condon_f=strength(bare).tolist(),
        linear_dipole_f=f.tolist(),
        interference_f=(4 * eig / 3 * np.sum(bare * (amp - bare), axis=1)).tolist(),
        linear_dipole_sum_f=float(first),
        dipole_closure_au2=float(closure),
    )


def _check(s, ref):
    diff = {k: float(np.max(abs(np.subtract(s[k][:12], ref[k][:12])))) for k in TOL}
    return dict(
        n=s["n"],
        L_bohr=s["L_bohr"],
        first12_errors=diff,
        passed=all(diff[k] < tol for k, tol in TOL.items())
        and abs(s["zpe_eV"] - ref["zpe_eV"]) < TOL["energy_eV"],
        zpe_difference_eV=s["zpe_eV"] - ref["zpe_eV"],
    )


def local(case):
    c = coefficients(case)
    stable = stability(case, c, max(BOXES))
    spectra = [
        solve(case, c, L, n)
        for L in BOXES
        for n in SIZES
        if max(BOXES) == L or n == max(SIZES)
    ]
    final = spectra.pop()
    tests = [_check(x, final) for x in spectra]
    harmonic = np.array(
        [
            0.0,
            0.0,
            0.5 * case["physical"]["derivatives"][-1]["ground_curvature_Ha_bohr2"],
        ]
    )
    base = solve(case, harmonic, max(BOXES), max(SIZES))
    zpe = HARTREE_EV * 0.5 * np.sqrt(2 * harmonic[2] / case["mass_me"])
    baseline = _check(base, dict(case["physical"]["sticks"], zpe_eV=float(zpe)))
    if not baseline["passed"]:
        raise ArithmeticError("unchanged harmonic model not recovered")
    # Global confining behavior alone is insufficient if the quartic has
    # a second, spurious minimum far outside the Taylor neighborhood.
    extrema = np.polynomial.Polynomial(c).deriv().roots()
    roots = np.real(extrema[abs(extrema.imag) < 1e-10])
    return dict(
        constrained=case["constrained"],
        common_potential_Ha_per_bohr_power=c.tolist(),
        globally_single_well=bool(c[4] > 0 and len(roots) == 1),
        stationary_points_bohr=roots.tolist(),
        stability=stable,
        grid_tests=tests,
        local_converged=all(t["passed"] for t in tests),
        harmonic_check=baseline,
        sticks=final,
    )


def controls(rows, control):
    if len(control["results"]) != 4:
        raise ValueError("incomplete validation points")
    out = []
    for i, trial in enumerate(control["results"]):
        if not (
            trial["index"] == i
            and trial["constrained"] == bool(i // 2)
            and trial["q_bohr"] == tail.POINTS[i % 2]
        ):
            raise ValueError("unmatched displacement")
        row = rows[int(trial["constrained"])]
        if row["constrained"] != trial["constrained"]:
            raise ValueError("unmatched case")
        target = trial["comparison"]
        q = trial["q_bohr"]
        ground = (
            np.polynomial.polynomial.polyval(
                q, row["common_potential_Ha_per_bohr_power"]
            )
            * HARTREE_EV
        )
        gap = np.array(target["quadratic_eV"][1:3])
        model = np.r_[ground, gap, ground + gap]
        diff = target["scf_eV"] - model
        out.append(
            dict(
                index=trial["index"],
                q_bohr=q,
                scf_minus_local_eV=diff.tolist(),
                passed=bool(max(abs(diff)) < control["tolerance_eV"]),
            )
        )
    return out


def run():
    start, cpu = perf_counter(), process_time()
    threads = {
        k: os.environ.get(k)
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    if len(os.sched_getaffinity(0)) != 1 or set(threads.values()) != {"1"}:
        raise ValueError("pin one core")
    load = [os.getloadavg()[0]]
    parent = json.loads(tail.ARCHIVE.read_bytes())
    rows = [local(case) for case in parent["results"]]
    control = json.loads(CTRL.read_bytes())
    tests = controls(rows, control)
    sha = control["source"]["sha256"].copy()
    for path in (Path(__file__).resolve(), CTRL):
        sha[str(path.relative_to(tail.ROOT))] = ce_structure.sha(path)
    if not all(ce_structure.sha(tail.ROOT / k) == v for k, v in sha.items()):
        raise ValueError("changed calculation source")
    load.append(os.getloadavg()[0])
    return dict(
        sha256=sha,
        results=rows,
        controls=tests,
        load=load,
        load_ok=max(load) < 16,
        affinity=sorted(os.sched_getaffinity(0)),
        threads=threads,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[1], run())
