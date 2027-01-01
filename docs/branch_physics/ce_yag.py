"""Ce:YAG vertical absorption. Periodic ionic field and an O8 response probe.

The effective polarizability is derived from *undoped* YAG optics. It is not
a fit to Ce spectra or a microscopic calculation of an isolated oxygen ion.
See ce_yag.md for the local, static, first-order approximation and controls.
"""

from __future__ import annotations

import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from atomx.constants import BOHR_RADIUS_M, HARTREE_CM1
from atomx.methods.csf.crystal_field import (
    _Y_kq,
    build_cf_operator,
    crystal_field_matrix,
    point_charge_bkq,
    point_charge_matrix,
)
from atomx.numerics.bspline.evaluate import eval_P, eval_Q
from atomx.properties.transitions.chiroptical import radiative_transitions_jj
from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import ce

# Electronic oscillator strength in the two-pole Sellmeier expansion for
# undoped YAG, Zelmon et al. (1998), doi:10.1364/AO.37.004933. No phonon.
EPS_ELECTRONIC = 1.0 + 2.28200


def _orbit(seed):
    """Ia-3d generators in integer units of the refinement (10^-5 cell)."""
    start = np.asarray(seed) * 100_000
    if not np.allclose(start, start.round(), rtol=0, atol=1e-9):
        raise ValueError("unsupported coordinate precision")
    todo, seen = [start.round().astype(int)], set()
    while todo:
        v = tuple(t % 100_000 for t in todo.pop())
        if v in seen:
            continue
        seen.add(v)
        x, y, z = v
        # Threefold, inversion, two site rotations around Y and I centring.
        todo.extend(
            [
                (y, z, x),
                (-x, -y, -z),
                (25_000 - x, z - 25_000, y + 25_000),
                (x, -y, 50_000 - z),
                (x + 50_000, y + 50_000, z + 50_000),
            ]
        )
    return np.array(sorted(seen)) / 100_000


def host(inputs):
    """Neutral periodic cell in bohr centred on the 24c substitution site."""
    y = (0.125, 0, 0.25)
    basis = [
        _orbit(s) for s in (y, (0, 0, 0), (0.375, 0, 0.25), inputs["oxygen_fractional"])
    ]
    counts = list(map(len, basis))
    if counts != [24, 16, 24, 96] or len(np.unique(np.vstack(basis), axis=0)) != 160:
        raise ValueError("inconsistent YAG Wyckoff orbits")
    cell = inputs["cell_angstrom"] / (BOHR_RADIUS_M * 1e10)
    sites = ((np.vstack(basis) - y + 0.5) % 1 - 0.5) * cell
    charges = np.repeat([3.0, 3.0, 3.0, -2.0], counts)
    oxygen = sites[charges == -2]
    cage = oxygen[np.argsort(np.linalg.norm(oxygen, axis=1))[:8]]
    return cell, sites, charges, cage


def _project_outer(cell, sites, charges, points, q, eta, cutoff, radius, order):
    """Project the harmonic remainder of the electron potential on a sphere."""
    field = ewald(
        [cell] * 3, sites, charges, [ce.SITE], eta, radius + cutoff / eta, cutoff
    )
    z, w = np.polynomial.legendre.leggauss(order)
    count = 2 * order + 1
    phi, theta = np.meshgrid(np.arange(count) * 2 * np.pi / count, np.arccos(z))
    xyz = radius * np.stack(
        [np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta)],
        axis=-1,
    ).reshape(-1, 3)
    # Remove the local terms at the sampling points before harmonic projection.
    # No regular-solid-harmonic extrapolation through an ion.
    v = np.concatenate(
        [
            (1.0 / cdist(u, points)) @ q - field.at(u)
            for u in np.array_split(xyz, (len(xyz) + 63) // 64)
        ]
    )
    weighted = v.reshape(theta.shape) * w[:, None] * (2 * np.pi / count)
    return {
        (k, m): (weighted * _Y_kq(k, m, theta, phi).conj()).sum()
        * np.sqrt((2 * k + 1) / (4 * np.pi))
        * HARTREE_CM1
        / radius**k
        for k in range(7)
        for m in range(-k, k + 1)
    }


def _direct(orbs, bsp, charges, order):
    return point_charge_matrix(
        orbs,
        bsp,
        ce.SPIN,
        charges,
        ce.SITE,
        include_odd=True,
        include_monopole=True,
        order=order,
    )


def _periodic(orbs, bsp, cell, sites, charges, eta, cutoff, radius, order, quadrature):
    box = max(bsp["t"][-1], bsp["tp"][-1])
    if not radius < box <= 2 * cell:
        raise ValueError(
            "expected the Ce radial box to contain the projection sphere and span at most two cells"
        )
    shifts = np.asarray(list(product(range(-2, 3), repeat=3))) * cell
    xyz = (sites + shifts[:, None, :]).reshape(-1, 3)
    distances = np.linalg.norm(xyz, axis=1)
    keep = (distances > 0) & (distances <= box)
    points, q = xyz[keep], np.tile(charges, len(shifts))[keep]
    b = _project_outer(cell, sites, charges, points, q, eta, cutoff, radius, order)
    operator = build_cf_operator(orbs, bsp, 58, bsp["ns"], b, hermiticity="strict")
    h = crystal_field_matrix(operator, ce.SPIN)
    # Block the exact short-range part to bound the number of added knots.
    pairs = list(zip(q, points, strict=True))
    for i in range(0, len(pairs), 96):
        h += _direct(orbs, bsp, pairs[i : i + 96], quadrature)
    return h


def _local_field(cell, sites, charges, cage, eta, cutoff, step):
    """Bare-host electric field at oxygen sites, excluding each ion itself."""
    # All eight can be omitted in a single Ewald call if the other seven
    # point-charge contributions are restored for each probe.
    field = ewald([cell] * 3, sites, charges, cage, eta, 8 + cutoff / eta, cutoff)
    delta = np.eye(3) * step
    x = cage[:, None, :]
    v = field.at((x - delta).reshape(-1, 3)) - field.at((x + delta).reshape(-1, 3))
    d = x - cage
    norms = np.linalg.norm(d, axis=-1)
    np.fill_diagonal(norms, np.inf)
    return v.reshape(len(cage), 3) / (2 * step) - 2 * np.sum(
        d / norms[:, :, None] ** 3, axis=1
    )


def _static_response(orbs, bsp, cage, moments, step, order):
    """Matrix of -p·δE via a centred derivative with the common point zero removed."""
    charges = [
        (s / (2 * step), x + s * step * p)
        for x, p in zip(cage, moments, strict=True)
        for s in (-1, 1)
    ]
    zero = sum(q / np.linalg.norm(x) for q, x in charges)
    return _direct(orbs, bsp, charges, order) + np.eye(len(ce.SPIN)) * zero


def _kernels(r, radius):
    """Half the squared rank-one field, decomposed as u0 + u2 P2."""
    inside = r < radius
    u2 = np.where(inside, r**2 / radius**6, 0.0)
    u0 = u2.copy()
    u0[~inside] = 0.5 / r[~inside] ** 4
    return u0, u2


def _self_energy(orbs, bsp, cage, alpha, order):
    """Project the *square* of the dipole field before restricting the space."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("expected a nonnegative polarizability")
    radii = np.linalg.norm(cage, axis=1)
    x, w = np.polynomial.legendre.leggauss(order)
    knots = np.unique(np.r_[bsp["t"], bsp["tp"], radii[radii < bsp["t"][-1]]])
    dr = np.diff(knots) / 2
    r = (knots[:-1, None] + (1 + x) * dr[:, None]).ravel()
    w = np.outer(dr, w).ravel()
    psi = {
        key: np.asarray([eval_P(p, bsp, r), eval_Q(q, bsp, r)])
        for key, (p, q) in orbs.items()
    }

    @lru_cache(None)
    def density(a, b):
        return w * np.sum(psi[a].conj() * psi[b], axis=0)

    result = np.zeros((len(ce.SPIN), len(ce.SPIN)), complex)
    for R, pos in zip(radii, cage, strict=True):
        u0, u2 = _kernels(r, R)
        # This 24-state space contains one orbital per kappa. The scalar
        # term is diagonal. Keep all allowed rank-two off-diagonal elements.
        for i, (n, k, _) in enumerate(ce.SPIN):
            weights = density((n, k), (n, k))
            result[i, i] -= alpha * (weights @ u0) / weights.sum()
        b = point_charge_bkq([(alpha, pos / R)], ce.SITE, kmax=2, r_inside=0.0)

        def radial(a, b, k, kernel=u2):
            rho = density(a, b)
            return rho.sum() if k == 0 else rho @ kernel

        op = build_cf_operator(
            orbs, bsp, 58, bsp["ns"], b, radial=radial, hermiticity="strict"
        )
        result += crystal_field_matrix(op, ce.SPIN)
    return result


def _bands(orbs, bsp, h, observed):
    if not np.isfinite(h).all() or not np.allclose(h, h.conj().T, rtol=0, atol=1e-11):
        raise ArithmeticError("non-Hermitian Ce Hamiltonian")
    e, c = np.linalg.eigh(h)
    d = (abs(c[14:]) ** 2).sum(axis=0)
    if (
        max(d[:14]) >= 0.5
        or min(d[14:]) <= 0.5
        or not np.allclose(e[::2], e[1::2], atol=1e-11, rtol=0)
    ):
        raise ArithmeticError("expected 4f and 5d Kramers manifolds")
    lines = radiative_transitions_jj(
        e, c, orbs, bsp, ce.SPIN, lower_indices=[0, 1], upper_indices=range(14, 24)
    )
    bands = (e[14::2] - e[0]) * HARTREE_CM1
    errors = bands[:2] - observed
    return dict(
        bands_cm1=bands.tolist(),
        wavelength_nm=(1e7 / bands).tolist(),
        error_cm1=errors.tolist(),
        relative_first_two=(errors / observed).tolist(),
        splitting_error_cm1=float(errors[1] - errors[0]),
        min_5d_in_upper=float(min(d[14:])),
        levels_Ha=e[::2].tolist(),
        oscillator_strength=[
            sum(t.oscillator_strength for t in lines if t.upper // 2 == k) / 2
            for k in range(7, 12)
        ],
    )


def assemble(orbs, bsp, diag, *, refine=False):
    """Return the static Hamiltonian (including diag), cross term and self-energy
    in Ha, polarizability in bohr³ and observed wavenumbers in cm⁻¹.
    """
    if (
        np.shape(diag) != (len(ce.SPIN),)
        or set(orbs) != set(ce.KEYS)
        or not np.isrealobj(diag)
        or not np.isfinite(diag).all()
    ):
        raise ValueError("expected ce.solve orbitals and diagonal")
    inputs = json.loads(Path(__file__).with_name("ce_lines.json").read_text())["yag"]
    cell, sites, charges, cage = host(inputs)
    eta, cutoff, radius, n, order, step = (
        (0.16, 7.0, 10.0, 14, 24, 5e-5) if refine else (0.18, 6.0, 9.0, 11, 16, 1e-4)
    )
    h = _periodic(orbs, bsp, cell, sites, charges, eta, cutoff, radius, n, order)
    alpha = 3 * cell**3 / (4 * np.pi * 96) * (EPS_ELECTRONIC - 1) / (EPS_ELECTRONIC + 2)
    moments = alpha * _local_field(cell, sites, charges, cage, eta, cutoff, step)
    cross = _static_response(orbs, bsp, cage, moments, step, order)
    sigma = _self_energy(orbs, bsp, cage, alpha, order)
    if np.linalg.eigvalsh(sigma).max() > 1e-12:
        raise ArithmeticError("non-passive oxygen response")
    h += np.diag(diag)
    observed = 1e7 / np.asarray(inputs["first_two_nm"])
    return h, cross, sigma, alpha, observed


def compare(orbs, bsp, diag, *, refine=False):
    """Use ce.solve state order, diagonal energies in Ha. Score only after assembly."""
    h, cross, sigma, alpha, observed = assemble(orbs, bsp, diag, refine=refine)
    return dict(
        alpha_bohr3=float(alpha),
        refine=refine,
        static=_bands(orbs, bsp, h, observed),
        self_only=_bands(orbs, bsp, h + sigma, observed),
        cross_only=_bands(orbs, bsp, h + cross, observed),
        induced=_bands(orbs, bsp, h + sigma + cross, observed),
    )


def provenance():
    """Identify all added inputs and the shared atomic baseline."""
    import hashlib

    root = Path(__file__).resolve().parents[2]
    info = ce.provenance()
    info["baseline"] = "c259c316d4e0be3d56f5f68f36d8d5e26f419079"
    for source in (
        Path(__file__).resolve(),
        root / "src/atomx/properties/transitions/la_radial.py",
    ):
        info["sha256"][str(source.relative_to(root))] = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()
    info["host_optics"] = {
        "doi": "10.1364/AO.37.004933",
        "epsilon_electronic": EPS_ELECTRONIC,
    }
    return info


def benchmark():
    """Time fresh SCF through both first bands and their oscillator strengths."""
    import os
    import resource
    from time import perf_counter, process_time

    results, timings = {}, []
    source = provenance()
    # Both routes include their ablations. Different physical problems.
    for ns, schedule in [(50, "ABBAABBAAB"), (80, "BA")]:
        for mode in schedule:
            load = os.getloadavg()[0]
            start, cpu = perf_counter(), process_time()
            orbs, bsp, d, runs = ce.solve(ns)
            scf = perf_counter() - start
            if mode == "A":
                result = ce.yag(orbs, bsp, d)["with_monopole"]
            else:
                result = compare(orbs, bsp, d)
            timings.append(
                dict(
                    ns=ns,
                    mode=mode,
                    wall_s=perf_counter() - start,
                    cpu_s=process_time() - cpu,
                    scf_wall_s=scf,
                    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    load_before=load,
                    load_after=os.getloadavg()[0],
                )
            )
            print(timings[-1], flush=True)
            entry = results.setdefault(str(ns), dict(scf=runs))
            if entry.setdefault(mode, result) != result:
                raise ArithmeticError("repeat changed the snapshot")
            if mode == "B" and "refined" not in entry:
                high = compare(orbs, bsp, d, refine=True)
                entry["refined"] = high
                for key in ("static", "cross_only", "self_only", "induced"):
                    for feature, tol in [
                        ("bands_cm1", 1e-3),
                        ("oscillator_strength", 1e-9),
                    ]:
                        np.testing.assert_allclose(
                            result[key][feature], high[key][feature], atol=tol, rtol=0
                        )
    if source != provenance():
        raise RuntimeError("inputs changed")
    return dict(
        source=source,
        results=results,
        timings=timings,
        load_ok=max(max(t["load_before"], t["load_after"]) for t in timings) < 16,
    )


if __name__ == "__main__":
    import sys

    report = benchmark()
    with Path(sys.argv[1]).open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
