"""Signed K Auger amplitudes into frozen, coupled two-hole residual ions.

The initial state is one 1s vacancy in an otherwise closed parent. All
one-electron states must use a common orthonormal spinor layout. Continuum
spinors are appended to this layout. Real Coulomb amplitudes in one box
basis are transformed only among residual CSFs with the same final J and
parity, never among distinct scattering states.
"""

import numpy as np

from atomx.angular import csf_hamiltonian as angular
from atomx.angular.recoupling import l_of_kappa


def magnetic_coefficients(parent, residual, pair, kappa):
    """Direct and signed exchange coefficients for each 2M of the residual.

    Use the stretched 1s vacancy (2M_i=+1) with 2m_e=1−2M. The rows are
    amplitudes to distinct product states, not probabilities. Columns
    multiply R^l_a(1s a, ε b), R^l_b(1s b, ε a), in that order. Each
    continuum state has the phase of the *same* orbital for all residuals.
    Pair is an ordered tuple of two (n, kappa) keys. The answer includes
    the sign of converting the coupled ionic CSF to the common ordering.
    """
    if type(kappa) is not int or not kappa or len(pair) != 2:
        raise ValueError("require an outgoing kappa and donor pair")
    occ = {(n, k): q for n, k, q in parent.pattern}
    hole = (1, -1)
    if (
        parent.total_J2 != 1
        or occ.get(hole) != 1
        or any(q != 2 * abs(k) for (n, k), q in occ.items() if (n, k) != hole)
        or any(key not in occ or key == hole for key in pair)
    ):
        raise ValueError("require a single K hole and closed donor shells")
    keys = tuple(sorted(occ))
    expected = {key: q - pair.count(key) + (key == hole) for key, q in occ.items()}
    if {key: q for key, q in expected.items() if q} != {
        (n, k): q for n, k, q in residual.pattern if q
    }:
        raise ValueError("residual occupations disagree with the donor pair")
    j = residual.total_J2
    result = np.zeros((j + 1, 2))
    ke = 2 * abs(kappa) - 1
    if (
        not abs(j - ke) <= 1 <= j + ke
        or (sum(l_of_kappa(k) for _, k in pair) + l_of_kappa(kappa)) % 2
    ):
        return result

    spinors = [(n, k, m) for n, k in keys for m in range(1 - 2 * abs(k), 2 * abs(k), 2)]
    (initial,) = angular.csf_magnetic_vector(parent, 1, keys)
    mask, sign = initial
    missing = [i for i in range(len(spinors)) if not mask & (1 << i)]
    if len(missing) != 1 or spinors[missing[0]][:2] != hole:
        raise ArithmeticError("ambiguous vacancy")
    h = missing[0]
    for row, mf in enumerate(range(-j, j + 1, 2)):
        me = 1 - mf
        if abs(me) > ke:
            continue
        for target, coeff in angular.csf_magnetic_vector(residual, mf, keys):
            a, b = [i for i in range(len(spinors)) if mask & ~target & (1 << i)]
            if spinors[a][:2] != pair[0]:
                a, b = b, a
            # a†_h a†_e a_b a_a. e is last in the canonical layout.
            phase = angular._ops_sign(
                mask, ((h, True), (len(spinors), True), (b, False), (a, False))
            )
            for col, (x, y) in enumerate(((a, b), (b, a))):
                terms = angular.two_body_angular(
                    *spinors[h][1:], kappa, me, *spinors[x][1:], *spinors[y][1:]
                )
                for rank, angle in terms:
                    if rank != l_of_kappa(spinors[x][1]):
                        raise ArithmeticError("unexpected 1s multipole")
                    result[row, col] += sign * coeff * phase * (-1) ** col * angle
    return result


def residual_strength(amplitudes, mixing):
    """Return coherent and diagonal-only strengths by continuum radial root.

    amplitudes[CSF, magnetic channel, energy] and one normalized real ionic
    eigenvector. Cross terms require one and the same outgoing spinor.
    """
    a, v = np.asarray(amplitudes), np.asarray(mixing)
    if (
        not np.isrealobj(a)
        or not np.isrealobj(v)
        or a.ndim != 3
        or 0 in a.shape
        or a.shape[:1] != v.shape
        or not np.isfinite(a).all()
        or not np.isfinite(v).all()
        or not abs(v @ v - 1) < 1e-10
    ):
        raise ValueError("require finite amplitudes and one normalized real root")
    rows = a * v[:, None, None]
    return np.sum(rows.sum(axis=0) ** 2, axis=0), np.sum(rows**2, axis=(0, 1))


def spectator_factors(signatures):
    """Project filled-shell rates onto the 4s occupation of each Ca K CSF.

    Columns count the probability of finding a given set of 0, 1 or 2
    occupied 4s spinors, with the m occupations treated statistically. This
    retains Nd spectators but does not use them as Auger donors.
    """
    if not signatures:
        raise ValueError("empty K block")
    q = []
    for sig in signatures:
        occ = {(n, k): c for n, k, c in sig.pattern}
        if (
            sig.total_J2 != 1
            or sum(occ.values()) != 19
            or occ.get((1, -1)) != 1
            or any(occ.get((n, k)) != 2 * abs(k) for n in (2, 3) for k in (-1, 1, -2))
            or sum(
                c
                for (n, k), c in occ.items()
                if (n, k) == (4, -1) or (k in (2, -3) and n >= 3)
            )
            != 2
        ):
            raise ValueError("expected 17 core and two active Ca electrons")
        q.append(occ.get((4, -1), 0))
    q = np.array(q)
    return np.column_stack([np.ones_like(q), q / 2, q * (q - 1) / 2])
