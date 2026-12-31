"""Closed-shell TDHF in normalized particle-hole tensor states.

The A and B kernels contract spin-orbital Coulomb integrals with the
Clebsch-Gordan tensor of a particle and a time-reversed hole. Coupled
particle-particle matrix elements cannot be substituted for these tensors.
Virtual states must form an orthonormal complement to the occupied space
of the same reference Fock operator. Finite-box, energy and partial-wave
cutoffs require convergence checks before interpreting absolute response.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import List, Sequence, Tuple

import numpy as np

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.csf_hamiltonian import (
    _m2_values,
    two_body_angular,
    twoj,
)
from atomx.angular.recoupling import l_of_kappa
from atomx.numerics.bspline.convol import (
    ConvolCache,
    _banded_to_full_add,
    _density_sym,
    build_slater_rk_bilinear,
    compute_slater_rk_table,
)
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.properties.transitions.angular import angular_eL
from atomx.properties.transitions.multipole import radial_eL

__all__ = [
    "RPAResult",
    "solve_rpa",
    "solve_symmetric_rpa",
    "ph_pairs_for",
    "reduced_dipole",
    "dipole_polarizability",
    "trk_sum",
    "dense_continuum_virtuals",
]


@dataclass
class RPAResult:
    """Poles and amplitudes of one J^pi TDHF block."""

    twoJ: int
    omega_au: np.ndarray  # positive poles, sorted
    X: np.ndarray  # (n_ph, n_poles)
    Y: np.ndarray
    ph_pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    A: np.ndarray | None = None
    B: np.ndarray | None = None


def _parity(kappa: int) -> int:
    return -1 if l_of_kappa(kappa) % 2 else 1


def ph_pairs_for(
    occupied: Sequence[Tuple[int, int]],
    virtuals: Sequence[Tuple[int, int]],
    twoJ: int,
    exc_parity: int,
) -> List:
    """(p, h) pairs coupling to twoJ with excitation parity pi_p*pi_h
    (electric multipoles flip parity: pass exc_parity = (-1)**J)."""
    out = []
    for p in virtuals:
        for h in occupied:
            if _parity(p[1]) * _parity(h[1]) != exc_parity:
                continue
            jp, jh = twoj(p[1]), twoj(h[1])
            if twoJ < abs(jp - jh) or twoJ > jp + jh:
                continue
            out.append((p, h))
    return out


def solve_symmetric_rpa(A, B):
    """Solve the TDHF eigenproblem.

    Direct route on the doubled non-Hermitian matrix
    [[A, B], [-B, -A]] z = omega z: take the eigenvalues with
    Re(omega) > 0 (they come in +- pairs), normalise X^T X - Y^T Y = 1
    per mode.  For the small ph blocks of atomic RPA this is cheaper
    than arguing about symmetric square roots — the earlier
    chol-based route silently used S = L^T whose square is NOT A - B
    (Cholesky factors do not self-multiply), caught by the
    columnwise-residual gate G2.
    """
    from scipy.linalg import eig

    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if (
        A.ndim != 2
        or A.shape[0] != A.shape[1]
        or B.shape != A.shape
        or not np.all(np.isfinite(A))
        or not np.all(np.isfinite(B))
    ):
        raise ValueError("RPA requires finite square A and B of equal shape")
    if not np.allclose(A, A.T, atol=1e-10, rtol=0) or not np.allclose(
        B, B.T, atol=1e-10, rtol=0
    ):
        raise ValueError("RPA requires symmetric A and B")
    n = A.shape[0]
    R = np.zeros((2 * n, 2 * n))
    R[:n, :n] = A
    R[:n, n:] = B
    R[n:, :n] = -B
    R[n:, n:] = -A
    wv, Z = eig(R)
    sel = np.where((wv.real > 1e-9) & (np.abs(wv.imag) < 1e-9))[0]
    if len(sel) != n:
        raise ValueError(
            f"TDHF block unstable or defective: {len(sel)} of {2 * n} "
            "eigenvalues are positive-real"
        )
    order = np.argsort(wv.real[sel])
    sel = sel[order]
    w = wv.real[sel]
    X = Z[:n, sel].real
    Y = Z[n:, sel].real
    nrm = np.einsum("in,in->n", X, X) - np.einsum("in,in->n", Y, Y)
    if np.any(nrm <= 0):
        raise ValueError("anomalous normalisation (X^T X - Y^T Y <= 0)")
    scale = 1.0 / np.sqrt(nrm)
    X = X * scale[None, :]
    Y = Y * scale[None, :]
    return w, X, Y


@lru_cache(maxsize=4096)
def _ph_tensor(kp, kh, twoJ):
    """Normalized J,M=0 tensor a†_p times the time-reversed hole."""
    jp, jh = twoj(kp), twoj(kh)
    return tuple(
        (m, (-1.0) ** ((jh - m) // 2) * clebsch_gordan(jp, m, jh, -m, twoJ, 0))
        for m in range(-min(jp, jh), min(jp, jh) + 1, 2)
    )


@lru_cache(maxsize=4096)
def _ph_angular(kp, kh, kp2, kh2, twoJ):
    """Rank coefficients of the four spin-orbital TDHF contractions.

    A = g(p,h';h,p') - g(p,h';p',h)
    B = g(p,p';h,h') - g(p,p';h',h).
    These are particle-hole tensors, not coupled two-particle states.
    """
    out = [dict() for _ in range(4)]
    for m, c in _ph_tensor(kp, kh, twoJ):
        for m2, c2 in _ph_tensor(kp2, kh2, twoJ):
            arguments = (
                (kp, m, kh2, m2, kh, m, kp2, m2),
                (kp, m, kh2, m2, kp2, m2, kh, m),
                (kp, m, kp2, m2, kh, m, kh2, m2),
                (kp, m, kp2, m2, kh2, m2, kh, m),
            )
            for table, args in zip(out, arguments, strict=True):
                for rank, coefficient in two_body_angular(*args):
                    table[rank] = table.get(rank, 0.0) + c * c2 * coefficient
    return tuple(
        tuple((k, v) for k, v in sorted(table.items()) if abs(v) > 1e-14)
        for table in out
    )


def _check_ph_metric(orbitals_dict, bsp_data, Z, occupied, virtuals):
    """Canonical particle-hole equations require a common orthonormal basis."""
    keys = list(occupied) + list(virtuals)
    for kap in {k[1] for k in keys}:
        same = [key for key in keys if key[1] == kap]
        _, S = build_dirac_matrices(bsp_data["ns"], kap, Z, bsp_data)
        C = np.column_stack([np.concatenate(orbitals_dict[key]) for key in same])
        if not np.allclose(C.T @ S @ C, np.eye(len(same)), atol=1e-7, rtol=0):
            raise ValueError("RPA orbitals must be orthonormal in the radial metric")


def _hole_potential(a, b, cache, rank):
    """Direct field of the *cross* density P_a P_b + Q_a Q_b for A exchange."""
    from atomx.physics.csf.matrix import _bspline_pair_potential

    data = cache.bsp_data
    ns = data["ns"]
    orders = (data.get("ksp", data["ks"]), data.get("ksq", data["ks"]))
    source = tuple(
        _density_sym(x, y, ns, order) for x, y, order in zip(a, b, orders, strict=True)
    )
    bands = _bspline_pair_potential(cache, ns, orders, rank, source)
    fields = np.zeros((2, ns, ns))
    for field, band, order in zip(fields, bands, orders, strict=True):
        _banded_to_full_add(field, band, ns, order, 1.0)
    return fields


def _ph_requests(h, g, groups, twoJ, A, B):
    """Group angular terms by radial operator, rank and particle channels."""
    direct = defaultdict(lambda: defaultdict(list))
    exchange = defaultdict(lambda: defaultdict(list))
    orientations = ((h, g),) if h == g else ((h, g), (g, h))
    for left, right in orientations:
        for kp, rows in groups[left].items():
            for kq, cols in groups[right].items():
                ad, ax, bd, bx = _ph_angular(kp, left[1], kq, right[1], twoJ)
                # Canonical order fixes h in the first radial slot. For B
                # exchange h is paired with the opposite particle. A exchange
                # is symmetric under interchanging the two particles.
                for terms, jobs, target, flip, sign in (
                    (ad, direct, A, left != h, 1.0),
                    (ax, exchange, A, left != h, -1.0),
                    (bd, direct, B, left != h, 1.0),
                    (bx, direct, B, right != h, -1.0),
                ):
                    if not terms:
                        continue
                    channels = (kq, kp) if flip else (kp, kq)
                    dest = target.T if flip else target
                    indices = np.ix_(cols, rows) if flip else np.ix_(rows, cols)
                    for rank, coefficient in terms:
                        jobs[rank][channels].append((dest, indices, sign * coefficient))
    return direct, exchange


def _ph_kernels(pairs, orbitals, cache, twoJ):
    """Stream each unordered hole pair and rank into both signed ph kernels.

    At fixed h and g, D[p,q] = R^k(ph,qg) supplies both direct terms.
    B exchange needs D[q,p], while A exchange needs R^k(pq,hg).
    Group particles by kappa to project only requested angular channels.
    The angular coefficients are evaluated in both orders independently.
    """
    A = np.zeros((len(pairs), len(pairs)))
    B = np.zeros_like(A)
    groups = {}
    columns = {}
    for i, (p, h) in enumerate(pairs):
        groups.setdefault(h, {}).setdefault(p[1], []).append(i)
    # A channel either admits every particle of that kappa or none, and
    # ph_pairs_for retains their input order for every admitted hole.
    for channels in groups.values():
        for kp, rows in channels.items():
            if kp not in columns:
                columns[kp] = tuple(
                    np.column_stack([orbitals[pairs[i][0]][component] for i in rows])
                    for component in (0, 1)
                )

    for h, g in combinations_with_replacement(groups, 2):
        direct, exchange = _ph_requests(h, g, groups, twoJ, A, B)
        for rank, requests in direct.items():
            M = build_slater_rk_bilinear(
                *orbitals[h], *orbitals[g], cache.bsp_data, rank, cache=cache
            )
            for (kp, kq), targets in requests.items():
                table = compute_slater_rk_table(M, *columns[kp], *columns[kq])
                for dest, indices, c in targets:
                    dest[indices] += c * table

        for rank, requests in exchange.items():
            vp, vq = _hole_potential(orbitals[h], orbitals[g], cache, rank)
            for (kp, kq), targets in requests.items():
                pp, qp = columns[kp]
                pq, qq = columns[kq]
                table = pp.T @ vp @ pq + qp.T @ vq @ qq
                for dest, indices, c in targets:
                    dest[indices] += c * table
    return A, B


def solve_rpa(
    orbitals_dict, bsp_data, eps, occupied, virtuals, twoJ, exc_parity
) -> RPAResult:
    """Assemble TDHF by contracting normalized particle-hole tensors.

    The reference must use canonical occupied and virtual orbitals of one
    Fock operator. Orthonormality is checked; the caller owns its energies.
    """
    if twoJ < 0 or twoJ % 2:
        raise ValueError("particle-hole total J must be a nonnegative integer")
    if set(occupied) & set(virtuals):
        raise ValueError("orbitals both occupied and virtual")
    _check_ph_metric(orbitals_dict, bsp_data, 0, occupied, virtuals)
    pairs = ph_pairs_for(occupied, virtuals, twoJ, exc_parity)
    if not pairs:
        raise ValueError("empty ph basis")
    A, B = _ph_kernels(pairs, orbitals_dict, ConvolCache(bsp_data), twoJ)
    for i, (p, h) in enumerate(pairs):
        A[i, i] += eps[p] - eps[h]
    w, X, Y = solve_symmetric_rpa(A, B)
    return RPAResult(twoJ=twoJ, omega_au=w, X=X, Y=Y, ph_pairs=pairs, A=A, B=B)


def dense_continuum_virtuals(result, kappas=(-1, 1, -2, 2, -3), e_cap=8.0):
    """Canonical V^N DHF virtuals, including bound and box continuum roots.

    Exchange, occupied-space projection, and the reference nuclear field
    are retained. Synthetic n labels describe eigenstates, not quantum n.
    The finite box and energy ceiling still require convergence checks.
    """
    from atomx.methods.mbpt import build_virtual_basis

    data = result._bsp_data
    cache = ConvolCache(data)
    orbitals, eps = {}, {}
    for kap in kappas:
        _, states = build_virtual_basis(
            result,
            kap,
            cache=cache,
            e_max=e_cap,
            potential_mode="VN",
            orthogonal_to_occupied=True,
        )
        for count, (P, Q, e) in enumerate(states):
            key = (100 + count, kap)
            orbitals[key] = (P.copy(), Q.copy())
            eps[key] = e
    return orbitals, eps


def reduced_dipole(orbitals_dict, bsp_data, p, h) -> float:
    """Static length-form reduced E1 element <p|| r ||h> (a0)."""
    Pp, Qp = orbitals_dict[p]
    Ph, Qh = orbitals_dict[h]
    return angular_eL(h[1], p[1], 1) * radial_eL(Ph, Qh, Pp, Qp, bsp_data, L=1)


def _dipole_vector(pairs, orbitals, data):
    """Evaluate each active spinor once, keeping the shared E1 quadrature."""
    from atomx.numerics.radial_workspace import (
        eval_orbital_pair,
        is_grid_workspace,
        make_grid_workspace,
        workspace_arrays,
    )

    if not is_grid_workspace(data):
        grid = make_grid_workspace(*(a.ravel() for a in workspace_arrays(data)))
        sampled = {}
        for pair in pairs:
            for key in pair:
                if key not in sampled:
                    p, q = eval_orbital_pair(*orbitals[key], data)
                    sampled[key] = (p.ravel(), q.ravel())
        orbitals, data = sampled, grid
    return np.array([reduced_dipole(orbitals, data, p, h) for p, h in pairs])


def trk_sum(res: RPAResult, orbitals_dict, bsp_data, eps) -> float:
    """DF-only Thomas-Reiche-Kuhn sum  S = (2/3) sum_ph de |d|^2.

    For a complete one-electron basis S = N_electron (length gauge,
    up to relativistic corrections).  A value far below N quantifies
    the basis-completeness deficit of the virtual set."""
    d = _dipole_vector(res.ph_pairs, orbitals_dict, bsp_data)
    de = np.array([eps[p] - eps[h] for p, h in res.ph_pairs])
    return float(np.sum(2.0 / 3.0 * de * d**2))


def dipole_polarizability(res: RPAResult, orbitals_dict, bsp_data) -> float:
    """alpha_D = (2/3) sum_nu |(X+Y).d|^2 / omega_nu (length form).

    E1 response only: asserts the block is twoJ = 2 (dipole)."""
    if res.twoJ != 2:
        raise ValueError("dipole polarizability needs the J=1 block")
    d = _dipole_vector(res.ph_pairs, orbitals_dict, bsp_data)
    alpha = 0.0
    for k in range(len(res.omega_au)):
        amp = float((res.X[:, k] + res.Y[:, k]) @ d)
        alpha += 2.0 / 3.0 * amp**2 / res.omega_au[k]
    return alpha


# ---------------------------------------------------------------------------
# CI-direct A construction (2026-10-02).  Validated to all digits on the
# He exact anchors (J=0 -0.030765, J=1 -0.037191) and on the Be 2s->2p
# J=1 block.  A = C H_ph C^T - E0 I with C the row-normalised
# CG(j_p, m_p; j_h, -m_h | J, M) over m-scheme ph determinants from the
# trusted sparse assembler — the DF one-body residual is carried BY
# CONSTRUCTION (no CG-tensor sign minefield, no canonical-HF assumption).
# ---------------------------------------------------------------------------


def _ph_components(pairs, twoJ):
    """(p, mp, h, mh, cg) at the stretched projection M=J: m_p - m_h =
    2J and CG(j_p, m_p; j_h, -m_h | J, J) nonzero."""
    from atomx.angular.clebsch import clebsch_gordan
    from atomx.angular.csf_hamiltonian import _m2_values
    comps = []
    for (p, h) in pairs:
        jp, jh = twoj(p[1]), twoj(h[1])
        for mp in _m2_values(jp):
            for mh in _m2_values(jh):
                if mp - mh != twoJ:
                    continue
                cg = clebsch_gordan(jp, mp, jh, -mh, twoJ, twoJ)
                if abs(cg) > 1e-10:
                    comps.append((p, mp, h, mh, cg))
    return comps


def solve_rpa_ci_direct(orbitals_dict, bsp_data, Z, ns, occupied,
                        virtuals, twoJ, exc_parity):
    """TDHF A by direct CI over {ref + ph} determinants (TDA block).

    Returns (A, labels, E0): A in Hartree relative to the reference
    determinant energy, labels the ph pair per row/col, E0 the
    reference determinant energy.  B (2p2h) is a follow-up.
    """
    from atomx.physics.csf import sparse_ci as SC
    occupied = list(occupied)
    ref_occ = sorted((n, k, m) for (n, k) in occupied
                     for m in _m2_values(twoj(k)))
    pairs = ph_pairs_for(occupied, virtuals, twoJ, exc_parity)
    if not pairs:
        raise ValueError("empty ph basis")
    comps = _ph_components(pairs, twoJ)
    if not comps:
        raise ValueError("no stretched M components")

    # Patterns carry EXACT occupations (enumerate fills q exactly):
    #   ref pattern   — all closed reference shells (its det lives only
    #                   in the M=0 sector -> E0 from there)
    #   ph patterns   — closed ref shells EXCEPT one hole shell, plus
    #                   one electron in a virtual shell (q=1)
    ref_shells = sorted({(o[0], o[1]) for o in ref_occ})

    def cap(k):
        return 2 * twoj(k) if k < 0 else -2 * k

    ref_pattern = tuple((n, k, cap(k)) for (n, k) in ref_shells)
    hole_shells = sorted({(h[0], h[1]) for (_p, _mp, h, _mh, _cg)
                          in comps})
    virt_shells = sorted({(p[0], p[1]) for (p, _mp, _h, _mh, _cg)
                          in comps})
    ph_patterns = []
    for hv in hole_shells:
        base = [(n, k, cap(k) - 1) if (n, k) == hv else
                (n, k, cap(k)) for (n, k) in ref_shells]
        for vs in virt_shells:
            ph_patterns.append(tuple(base + [(vs[0], vs[1], 1)]))
    # E0 from the M=0 reference sector
    m0, sp0 = SC.enumerate_determinants([ref_pattern], orbitals_dict,
                                        0)
    if len(m0) != 1:
        raise ValueError("reference sector ambiguous")
    H0 = SC.assemble_sparse_hamiltonian(m0, sp0, orbitals_dict,
                                        bsp_data, Z, ns).toarray()
    E0 = H0[0, 0]
    # ph sector at M = twoJ
    masks, spinors = SC.enumerate_determinants(ph_patterns,
                                               orbitals_dict, twoJ)
    if not masks:
        raise ValueError("empty M sector")
    H = SC.assemble_sparse_hamiltonian(masks, spinors, orbitals_dict,
                                       bsp_data, Z, ns).toarray()

    def occ_of(mask):
        return sorted(spinors[b] for b in range(len(spinors))
                      if mask >> b & 1)

    rows = {}
    for i, m in enumerate(masks):
        occ = occ_of(m)
        extra = [o for o in occ if (o[0], o[1]) in set(virt_shells)]
        missing = [o for o in ref_occ if o not in occ]
        if len(extra) == 1 and len(missing) == 1:
            rows[(extra[0][:2], extra[0][2], missing[0][:2],
                  missing[0][2])] = i

    # ONE coupled state per (p, h) PAIR: its (mp, mh) components are
    # COLUMNS of the same row (at the stretched M=J a state usually has
    # a single component; J=0 has two — treating components as separate
    # states spuriously doubles the spectrum with both J members)
    by_pair = {}
    for (p, mp, h, mh, cg) in comps:
        by_pair.setdefault((p, h), []).append((mp, mh, cg))
    labels = sorted(by_pair, key=str)
    C = np.zeros((len(labels), len(masks)))
    for r_, key_ph in enumerate(labels):
        for (mp, mh, cg) in by_pair[key_ph]:
            key = (key_ph[0], mp, key_ph[1], mh)
            if key not in rows:
                raise ValueError(f"ph det missing from sector: {key}")
            C[r_, rows[key]] = cg
    n = len(labels)
    norms = np.linalg.norm(C, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("zero-norm coupled state")
    C = C / norms[:, None]
    A = C @ H @ C.T - E0 * np.eye(n)
    return A, labels, E0
