"""Ce IV absolute lines and the seven-ligand model from PR 105. No fit."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.integrate import trapezoid

from atomx.angular.csf_hamiltonian import _m2_values, twoj
from atomx.constants import BOHR_RADIUS_M, HARTREE_CM1
from atomx.methods.csf.crystal_field import (
    build_cf_operator,
    crystal_field_matrix,
    point_charge_bkq,
    point_charge_matrix,
)
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.numerics.bspline.evaluate import eval_P, eval_Q
from atomx.properties.transitions.chiroptical import (
    radiative_transitions_jj,
    synthesize_chiroptical_spectrum,
)

KEYS = ((4, 3), (4, -4), (5, 2), (5, -3))
SPIN = [(n, k, m) for n, k in KEYS for m in _m2_values(twoj(k))]
SITE = (0.0, 0.0, 0.0)
C5 = [
    (-0.9, (4.3, 0.8, 1.4)),
    (-0.9, (-1.6, 4.1, 1.2)),
    (-0.9, (-2.3, -3.5, 1.7)),
    (-0.8, (1.2, -3.9, -1.9)),
    (-0.7, (3.2, -1.5, -2.8)),
    (-0.7, (-3.6, 1.1, -2.4)),
    (-0.6, (0.5, 1.8, -4.4)),
]


def _solve_one(key, ns):
    n, k = key
    shells = [
        Subshell(n=i, kappa=ka, occupation=float(twoj(ka) + 1))
        for i, lmax in enumerate([0, 1, 2, 2, 1], 1)
        for ell in range(lmax + 1)
        for ka in (ell, -ell - 1)
        if ka
    ]
    shells.append(Subshell(n=n, kappa=k, occupation=1.0))
    solver = DFSolver(
        Z=58, subshells=shells, ns=ns, ks=9, starting_potential="tfda", nuclear="point"
    )
    res = solver.solve()
    if not res.converged:
        raise RuntimeError((n, k, res.residual))
    run = dict(
        key=[n, k],
        E_Ha=float(res.total_energy),
        iterations=int(res.iterations),
        residual=float(res.residual),
    )
    return res.orbitals_by_subshell()[n, k][:2], solver.bsp_data, run


def solve(ns, parallel=False):
    orbs, diag, runs = {}, [], []
    if parallel:
        with ProcessPoolExecutor(
            max_workers=4, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(_solve_one, KEYS, [ns] * 4))
    else:
        results = [_solve_one(key, ns) for key in KEYS]
    bsp = results[0][1]
    for key, (orb, grid, run) in zip(KEYS, results, strict=True):
        for name in ("t", "tp", "gr", "grw"):
            if not np.array_equal(bsp.get(name), grid.get(name)):
                raise RuntimeError("inconsistent radial bases")
        orbs[key] = orb
        runs.append(run)
        diag.extend([run["E_Ha"]] * (twoj(key[1]) + 1))
    return orbs, bsp, np.array(diag) - min(diag), runs


def lines(e, c, orbs, bsp, gauge):
    return radiative_transitions_jj(
        e,
        c,
        orbs,
        bsp,
        SPIN,
        gauge=gauge,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )


def free_ion(orbs, bsp, diag):
    refs = json.loads(Path(__file__).with_name("ce_lines.json").read_text())
    results = {}
    for gauge in ("length", "velocity"):
        tr = lines(diag, np.eye(24), orbs, bsp, gauge)
        for lo, up, wavelength in refs["pairs_nm"]:
            group = [
                x
                for x in tr
                if SPIN[x.lower][:2] == KEYS[lo] and SPIN[x.upper][:2] == KEYS[up]
            ]
            assert len(group) == (twoj(KEYS[lo][1]) + 1) * (twoj(KEYS[up][1]) + 1)
            calc = group[0].energy_cm1
            obs = 1e7 / wavelength
            row = results.setdefault(
                f"{lo}-{up}",
                dict(
                    measured_nm=wavelength,
                    theory_cm1=calc,
                    error_cm1=calc - obs,
                    relative=calc / obs - 1,
                ),
            )
            row[gauge] = dict(
                f=sum(t.oscillator_strength for t in group) / (twoj(KEYS[lo][1]) + 1),
                A_per_s=sum(t.einstein_A_s for t in group) / (twoj(KEYS[up][1]) + 1),
            )
    return results


def reference(orbs, bsp, order=16):
    """Scalar per-ligand reference with explicit inside/outside radial integrals."""
    x, w = np.polynomial.legendre.leggauss(order)
    knots = np.unique(np.r_[bsp["t"], [np.linalg.norm(v) for _, v in C5]])
    d = np.diff(knots) / 2
    r = (knots[:-1, None] + (1 + x) * d[:, None]).ravel()
    w = np.outer(d, w).ravel()
    y = {
        key: np.array([eval_P(p, bsp, r), eval_Q(q, bsp, r)])
        for key, (p, q) in orbs.items()
    }

    def one(charge, position):
        radius = np.linalg.norm(position)
        # B on a unit sphere supplies just the angular factors and charge.
        b = point_charge_bkq(
            [(charge, np.array(position) / radius)],
            SITE,
            r_inside=0.0,
            include_odd=True,
        )
        inside = r < radius

        @lru_cache(None)
        def radial(a, b, k):
            rho = w * (y[a] * y[b]).sum(axis=0)
            if k == 0:
                return rho.sum()
            return (rho[inside] @ r[inside] ** k) / radius ** (k + 1) + radius**k * (
                rho[~inside] @ r[~inside] ** (-k - 1)
            )

        return crystal_field_matrix(
            build_cf_operator(
                orbs, bsp, 58, bsp["ns"], b, radial=radial, hermiticity="strict"
            ),
            SPIN,
        )

    return sum(one(q, v) for q, v in C5)


def emission(orbs, bsp, diag, cf, gauge="length"):
    e, c = np.linalg.eigh(np.diag(diag) + cf)
    d = (abs(c[14:]) ** 2).sum(axis=0)
    if not (max(d[:14]) < 0.5 and min(d[14:]) > 0.5):
        raise ValueError("4f and 5d manifolds interleaved")
    tr = lines(e, c, orbs, bsp, gauge)
    nm = np.linspace(100.0, 600.0, 1001)
    spec = synthesize_chiroptical_spectrum(
        tr,
        e,
        nm,
        mode="emission",
        temperature_K=298.15,
        initial_indices=range(14, 24),
        fwhm_nm=15.0,
    )
    i = int(spec["intensity"].argmax())
    area = sum(t.einstein_A_s * spec["weights"][t.upper] for t in tr)
    np.testing.assert_allclose(trapezoid(spec["intensity"], nm), area, rtol=1e-10)
    return dict(
        gap_cm1=(e[14] - e[13]) * HARTREE_CM1,
        peak_nm=nm[i],
        peak_g=spec["g_spectrum"][i],
        area_per_s=area,
        max_5d_in_lower=max(d[:14]),
        min_5d_in_upper=min(d[14:]),
    ), spec


def yag(orbs, bsp, diag):
    """YAG 24c O8 shell, fixed before scoring. See Table 2.4 of 2021ORLE3182."""
    inputs = json.loads(Path(__file__).with_name("ce_lines.json").read_text())["yag"]
    x, y, z = inputs["oxygen_fractional"]
    # 96h positions about (1/8,0,1/4) generated by the site's D2 rotations.
    offsets = []
    for u, v, w in [(x - 0.125, y, z - 0.25), (z - 0.125, x, y - 0.25)]:
        offsets.extend([(u, v, w), (u, -v, -w), (-u, w, v), (-u, -w, -v)])
    cell = inputs["cell_angstrom"]
    shell = np.array(offsets) * cell
    results = {}
    for label, sign, odd in (
        ("even", 1, False),
        ("full", 1, True),
        ("partner", -1, True),
        ("with_monopole", 1, True),
    ):
        charges = [(-2.0, pos) for pos in sign * shell / (BOHR_RADIUS_M * 1e10)]
        cf = point_charge_matrix(
            orbs,
            bsp,
            SPIN,
            charges,
            SITE,
            include_odd=odd,
            include_monopole=label == "with_monopole",
        )
        e, c = np.linalg.eigh(np.diag(diag) + cf)
        d = (abs(c[14:]) ** 2).sum(axis=0)
        if max(d[:14]) >= 0.5 or min(d[14:]) <= 0.5:
            raise ValueError("different manifold identification needed for YAG")
        np.testing.assert_allclose(e[::2], e[1::2], atol=1e-12, rtol=0)
        tr = radiative_transitions_jj(
            e, c, orbs, bsp, SPIN, lower_indices=[0, 1], upper_indices=range(14, 24)
        )
        bands = (e[14::2] - e[0]) * HARTREE_CM1
        f = [
            sum(line.oscillator_strength for line in tr if line.upper // 2 == k) / 2
            for k in range(7, 12)
        ]
        yspec = synthesize_chiroptical_spectrum(
            tr,
            e,
            np.arange(80.0, 701.0, 0.5),
            mode="absorption",
            populations=[0.5, 0.5] + [0.0] * 22,
            fwhm_nm=15.0,
        )
        results[label] = dict(
            bands_cm1=bands.tolist(),
            wavelength_nm=(1.0e7 / bands).tolist(),
            relative_first_two=(
                bands[:2] * np.array(inputs["first_two_nm"]) / 1.0e7 - 1
            ).tolist(),
            oscillator_strength=f,
            max_abs_local_g=float(abs(yspec["g_spectrum"]).max()),
        )
        if label == "full":
            direct = yspec
        elif label == "partner":
            for k, parity in (("intensity", 1), ("differential", -1)):
                rel = np.linalg.norm(yspec[k] - parity * direct[k]) / np.linalg.norm(
                    direct[k]
                )
                if rel >= 1.0e-10 or not np.isfinite(rel):
                    raise ArithmeticError("inversion-related sites fail to cancel")
                results["relative_residual_" + k] = rel
    return results


def compare(ns):
    orbs, bsp, d, runs = solve(ns)
    h = point_charge_matrix(orbs, bsp, SPIN, C5, SITE, include_odd=True)
    high = point_charge_matrix(orbs, bsp, SPIN, C5, SITE, include_odd=True, order=32)
    scalar = reference(orbs, bsp)

    def delta(a, b):
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    if max(delta(h, high), delta(h, scalar)) >= 1.0e-10:
        raise ArithmeticError("point-charge quadrature check failed")
    # Reproduce the PR's interior-only extrapolation solely as a negative control.
    b = point_charge_bkq(C5, SITE, r_inside=1.5, include_odd=True)
    old = crystal_field_matrix(
        build_cf_operator(orbs, bsp, 58, ns, b, hermiticity="strict"), SPIN
    )
    free = free_ion(orbs, bsp, d)
    return dict(
        ns=ns,
        yag=yag(orbs, bsp, d),
        scf=runs,
        lines=free,
        mae_cm1=float(np.mean([abs(row["error_cm1"]) for row in free.values()])),
        all_lines_within_one_percent=bool(
            max(abs(row["relative"]) for row in free.values()) < 0.01
        ),
        scalar_rel=delta(h, scalar),
        order32_rel=delta(h, high),
        extrapolated_5d_rel=delta(old[14:, 14:], h[14:, 14:]),
        extrapolated_fd_rel=delta(old[:14, 14:], h[:14, 14:]),
        extrapolated=emission(orbs, bsp, d, old)[0],
        length=emission(orbs, bsp, d, h)[0],
        velocity=emission(orbs, bsp, d, h, "velocity")[0],
    )


def timed(mode):
    t0 = perf_counter()
    orbs, bsp, d, runs = solve(50, mode == "pool")
    t1 = perf_counter()
    h = (
        reference(orbs, bsp)
        if mode == "scalar"
        else point_charge_matrix(orbs, bsp, SPIN, C5, SITE, include_odd=True)
    )
    t2 = perf_counter()
    summary, spec = emission(orbs, bsp, d, h)
    t3 = perf_counter()
    return dict(
        mode=mode,
        scf=t1 - t0,
        cf=t2 - t1,
        radiative=t3 - t2,
        total=t3 - t0,
        load1=os.getloadavg()[0],
    ), [d, h, spec["intensity"], spec["differential"]]


def benchmark():
    methods = ["scalar", "batch", "pool"]
    times = []
    warm, ref = timed("batch")
    for mode in (methods + methods[::-1]) * 2:
        row, now = timed(mode)
        for a, b in zip(now, ref, strict=True):
            if np.linalg.norm(a - b) > 1.0e-10 * np.linalg.norm(b):
                raise ArithmeticError("paired run changed the state or observable")
        times.append(row)
        print(row, flush=True)
    med = {
        m: {
            k: float(np.median([r[k] for r in times if r["mode"] == m]))
            for k in ("scf", "cf", "radiative", "total")
        }
        for m in methods
    }
    return dict(
        seconds=times,
        first_batch=warm,
        medians=med,
        load_ok=bool(max(r["load1"] for r in times + [warm]) < 16),
    )


def provenance():
    root = Path(__file__).resolve().parents[2]
    sources = [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("ce_lines.json"),
    ]
    sources += [
        root / "src" / "atomx" / s
        for s in (
            "constants.py",
            "methods/dirac_fock.py",
            "numerics/bspline/evaluate.py",
            "methods/csf/crystal_field.py",
            "properties/transitions/chiroptical.py",
            "properties/transitions/multipole.py",
        )
    ]
    return dict(
        sha256={
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sources
        },
        baseline="c4dfc66a1a65dd48ef91f60dd17a20aed8e231f2",
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        affinity=sorted(os.sched_getaffinity(0)),
        threads={
            k: os.getenv(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },
    )


if __name__ == "__main__":
    import sys

    info = provenance()
    timing = benchmark()
    probes = [compare(n) for n in (50, 80)]
    if info != provenance():
        raise RuntimeError("inputs changed during calculation")
    result = dict(source=info, timing=timing, results=probes)
    with Path(sys.argv[1]).open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(timing["medians"], timing["load_ok"])
