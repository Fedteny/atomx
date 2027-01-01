"""Diagonal G0W0 for attachment to a spherical closed Dirac–Fock core.

Only the correlation part of W enters the two time orders. Bare exchange is
in the canonical reference. Direct RPA uses positive-energy spinors in the
same field. This omits vertex, SOX, off-diagonal Dyson and self-consistency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from atomx.angular.coefficients import reduced_C_jj
from atomx.angular.recoupling import l_of_kappa
from atomx.methods.dirac_fock import SCFResult
from atomx.methods.mbpt import _build_closed_shell_focks, _virtual_basis_from_fock
from atomx.methods.mbpt_transitions import DiagonalSelfEnergy
from atomx.methods.rpa import _check_ph_metric
from atomx.numerics.bspline.convol import (
    ConvolCache,
    build_slater_rk_bilinear,
    compute_slater_rk_table,
)


@dataclass
class _Channels:
    anchor: tuple
    partners: tuple
    angular: np.ndarray
    columns: tuple


def _select(anchor, partners, rank, norm, orbitals):
    """One radial block with all allowed angular channels in canonical order."""
    angular = np.array([reduced_C_jj(anchor[1], b[1], rank) for b in partners])
    indices = np.flatnonzero(angular)
    if not indices.size:
        return None
    keys = tuple(partners[i] for i in indices)
    columns = tuple(np.column_stack([orbitals[key][j] for key in keys]) for j in (0, 1))
    return _Channels(orbitals[anchor], keys, angular[indices] / np.sqrt(norm), columns)


def _block(a, b, cache, rank):
    op = build_slater_rk_bilinear(
        *a.anchor, *b.anchor, cache.bsp_data, rank, cache=cache, factored=True
    )
    table = compute_slater_rk_table(op, *a.columns, *b.columns)
    return a.angular[:, None] * table * b.angular[None, :]


def _ring_transform(holes, gap, cache, rank):
    """Direct RPA has A−B=D, A+B=D+2K. Return Ω and X+Y."""
    if not np.isfinite(gap).all() or min(gap) <= 0:
        raise ValueError("require strictly positive canonical particle-hole gaps")
    bounds = np.cumsum([0] + [len(h.partners) for h in holes])
    matrix = np.zeros((len(gap), len(gap)))
    for i, h in enumerate(holes):
        for j in range(i, len(holes)):
            rows = slice(bounds[i], bounds[i + 1])
            cols = slice(bounds[j], bounds[j + 1])
            matrix[rows, cols] = _block(h, holes[j], cache, rank)
    # Only the upper triangle is stored and read by the symmetric solver.
    d = np.sqrt(gap)
    matrix *= 2 * d[:, None]
    matrix *= d[None, :]
    matrix.flat[:: len(gap) + 1] += gap**2
    square, rotation = eigh(matrix, lower=False, overwrite_a=True)
    if square[0] <= 0 or not np.isfinite(square).all():
        raise ArithmeticError("unstable direct RPA")
    omega = np.sqrt(square)
    return omega, d[:, None] * rotation / np.sqrt(omega)[None, :]


def build_closed_core_gw(
    core,
    targets,
    *,
    lmax,
    cutoff,
    reference_identity,
    max_pairs=2500,
    max_terms=12_000_000,
    max_field_bytes=256 * 1024**2,
):
    """Build scalar self-energies for first empty (n,κ) bound states.

    The caller identifies a canonical spherical Dirac–Coulomb closed-core
    snapshot including its radial workspace, Hamiltonian, states and metric.
    Retain every projected virtual with l<=lmax and ε<cutoff in Ha, including
    the attached state in the intermediate sum. Keep both spin-orbit partners.
    Return the target spinors, immutable pole models and diagnostics. The
    signed reduced-C convention cancels between density and mode phases.

    max_pairs limits the largest dense ph rank dimension, max_terms the total
    scalar pole slots before exact-zero removal. max_field_bytes caps the
    dense Fock and overlap matrix payload. These are individual payload
    limits, not an estimate of process peak memory.
    """
    targets = tuple(targets)
    if not isinstance(core, SCFResult):
        raise TypeError("a native B-spline Dirac–Fock SCFResult is required")
    if (
        not core.converged
        or not core.subshells
        or any(sh.occupation != 2 * abs(sh.kappa) for sh in core.subshells)
    ):
        raise ValueError("a converged fully occupied closed shell is required")
    spec = core.calculation_spec
    if (
        spec is None
        or spec.engine != "bspline"
        or spec.method != "DHF"
        or spec.physics["exchange"] != "hf"
        or spec.physics["screening_potential"] is not None
        or spec.corrections
        or "jj_configurations" in spec.state
        or spec.Z != core.Z
        or sorted(spec.state["subshells"])
        != sorted((sh.n, sh.kappa, sh.occupation) for sh in core.subshells)
    ):
        raise ValueError("require an uncorrected Dirac–Coulomb core")
    if any(
        not isinstance(key, tuple)
        or len(key) != 2
        or any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) for i in key)
        for key in targets
    ):
        raise ValueError("require integer (n, kappa) targets")
    if not isinstance(reference_identity, str) or not reference_identity.strip():
        raise ValueError("missing closed-core reference identity")
    if (
        type(lmax) is not int
        or lmax < max(sh.l for sh in core.subshells)
        or not isinstance(cutoff, (int, float, np.integer, np.floating))
        or isinstance(cutoff, bool)
        or not np.isfinite(cutoff)
        or cutoff <= 0
        or type(max_pairs) is not int
        or type(max_terms) is not int
        or type(max_field_bytes) is not int
        or min(max_pairs, max_terms, max_field_bytes) <= 0
    ):
        raise ValueError("invalid virtual space or working budget")
    data = core._bsp_data
    if 2 * (2 * lmax + 1) * (2 * data["ns"]) ** 2 * 8 > max_field_bytes:
        raise MemoryError("Fock fields exceed payload budget")
    occupied = tuple((sh.n, sh.kappa) for sh in core.subshells)
    kappas = [k for ell in range(lmax + 1) for k in (ell, -ell - 1) if k]
    first = {}
    for k in kappas:
        filling = sorted(n for n, ka in occupied if ka == k)
        start = l_of_kappa(k) + 1
        if filling != list(range(start, start + len(filling))):
            raise ValueError("non-contiguous occupied core")
        first[k] = start + len(filling)
    if (
        not targets
        or len(set(targets)) != len(targets)
        or any(n != first.get(k) for n, k in targets)
    ):
        raise ValueError("targets must be distinct first empty subshells")
    radial = core.orbitals_by_subshell()
    if set(radial) != set(occupied) or len({s.label for s in core.subshells}) != len(
        occupied
    ):
        raise ValueError("inconsistent core shell identity")
    orbitals, eps, virtual = {}, {}, []
    for sh in core.subshells:
        key = sh.n, sh.kappa
        p, q, occupation = radial[key]
        if occupation != sh.occupation:
            raise ValueError("inconsistent radial occupation")
        orbitals[key], eps[key] = (p, q), core.orbital_energies[sh.label]
    cache = ConvolCache(data)
    fields = _build_closed_shell_focks(core, kappas, cache=cache, potential_mode="VN")
    for k in kappas:
        _, states = _virtual_basis_from_fock(core, k, *fields[k], cutoff, True)
        # Labels above the bound series are ordered box roots.
        for n, (p, q, energy) in enumerate(states, first[k]):
            virtual.append((n, k))
            orbitals[n, k], eps[n, k] = (p, q), energy
    if any(a not in eps or eps[a] >= 0 for a in targets):
        raise ValueError("missing bound attachment orbital")
    _check_ph_metric(orbitals, data, core.Z, occupied, virtual)
    intermediate = occupied + tuple(virtual)
    poles = {a: [] for a in targets}
    weights = {a: [] for a in targets}
    count, moment_error = 0, 0.0
    dimensions = []
    for rank in range(lmax + max(sh.l for sh in core.subshells) + 1):
        holes, gaps = [], []
        for h in occupied:
            channel = _select(h, virtual, rank, 2 * rank + 1, orbitals)
            if channel is not None:
                holes.append(channel)
                gaps.extend(eps[p] - eps[h] for p in channel.partners)
        dimensions.append(len(gaps))
        if not holes:
            continue
        if len(gaps) > max_pairs:
            raise MemoryError("direct RPA rank exceeds pair budget")
        gap = np.asarray(gaps)
        omega, transform = _ring_transform(holes, gap, cache, rank)
        for a in targets:
            ext = _select(a, intermediate, rank, 2 * abs(a[1]), orbitals)
            if ext is None:
                continue
            count += len(ext.partners) * len(gaps)
            if count > max_terms:
                raise MemoryError("G0W0 pole budget exceeded")
            direct = np.hstack([_block(ext, h, cache, rank) for h in holes])
            weight = (direct @ transform) ** 2
            # An energy-weighted sum rule for every external channel.
            before = (direct**2) @ gap
            after = weight @ omega
            error = np.max(
                abs(before - after) / np.maximum(before, np.finfo(float).tiny)
            )
            if not np.isfinite(error) or error > 1e-10:
                raise ArithmeticError("direct RPA moment check failed")
            moment_error = max(moment_error, float(error))
            energy = np.array([eps[b] for b in ext.partners])
            sign = np.array([-1 if b in occupied else 1 for b in ext.partners])
            poles[a].append((energy[:, None] + sign[:, None] * omega).ravel())
            weights[a].append(weight.ravel())
    models = {
        a: DiagonalSelfEnergy(
            eps[a],
            np.concatenate(poles[a]),
            np.concatenate(weights[a]),
            f"{reference_identity}:direct-G0W0:{a}:L={lmax}:cutoff_Ha={cutoff!r}",
        )
        for a in targets
    }
    report = dict(
        virtual_count=len(virtual),
        ph_dimensions=dimensions,
        pole_slots=count,
        max_moment_relative_error=moment_error,
    )
    return {a: orbitals[a] for a in targets}, models, report
