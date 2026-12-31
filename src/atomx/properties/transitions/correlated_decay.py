"""Signed two-electron decay amplitudes and Hermitian box dispersion."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.sparse import coo_matrix

from atomx.angular import csf_hamiltonian as angular
from atomx.angular.recoupling import l_of_kappa
from atomx.angular.wigner import wigner_3j


def _bits(mask):
    while mask:
        idx = (mask & -mask).bit_length() - 1
        yield idx
        mask ^= 1 << idx


@lru_cache(maxsize=100000)
def _angles(h, a, b, k, me):
    return tuple((j, w) for j, w in angular.two_body_angular(*h, k, me, *a, *b))


def _magnetic_projection(ji, jf, k, second):
    # Fixed stretched M_i. One nonzero Clebsch-Gordan coefficient is
    # sufficient for the scalar transition to the coupled final state.
    je = 2 * abs(k) - 1
    candidates = []
    for m in range(-jf, jf + 1, 2):
        me = ji - m
        if abs(me) > je:
            continue
        c = (
            (-1) ** ((jf - je + ji) // 2)
            * np.sqrt(ji + 1)
            * wigner_3j(jf, je, ji, m, me, -ji)
        )
        if c:
            candidates.append((abs(c), c, m, me))
    if not candidates:
        raise ArithmeticError("absent allowed coupled product")
    _, cg, m, me = sorted(candidates, reverse=True)[int(second and len(candidates) > 1)]
    return cg, m, me


def _parity(sig):
    return (-1) ** sum(q * l_of_kappa(k) for _, k, q in sig.pattern)


def vertices(initial, final, core, *, second=False):
    """Factor <(residual, ε κ) Ji | V_C | vacancy Ji> into signed radial keys.

    Each initial CSF has one core vacancy and two active electrons. Only
    double substitutions refilling the vacancy are included. A donor from
    the same nκ as the missing spinor is excluded. All states share a
    canonical radial basis. For each outgoing kappa the returned sparse
    map multiplies radial Slater integrals in key order; output rows are
    flattened in (final CSF, initial CSF) order. A second product projection
    is available for phase and normalization checks.
    """
    if not initial or not final or not core or len(set(core)) != len(core):
        raise ValueError("require two CSF blocks and a distinct closed core")
    ji, jf = initial[0].total_J2, final[0].total_J2
    pi, pf = _parity(initial[0]), _parity(final[0])
    if any(
        (s.total_J2, _parity(s)) != (j, p)
        for group, j, p in ((initial, ji, pi), (final, jf, pf))
        for s in group
    ):
        raise ValueError("mixed angular sector")
    n = sum(2 * abs(k) for _, k in core)
    if any(
        sum(q for _, _, q in s.pattern) != n + extra
        for group, extra in ((initial, 1), (final, 0))
        for s in group
    ):
        raise ValueError("wrong electron counts")
    keys = tuple(
        sorted(
            set(core)
            | {
                (a, k)
                for group in (initial, final)
                for s in group
                for a, k, q in s.pattern
            }
        )
    )
    bits = [(a, k, m) for a, k in keys for m in range(1 - 2 * abs(k), 2 * abs(k), 2)]
    full = sum(1 << i for i, x in enumerate(bits) if x[:2] in core)
    by_mask = defaultdict(list)
    for je in range(abs(ji - jf), ji + jf + 1, 2):
        k = (je + 1) // 2
        if (-1) ** l_of_kappa(k) != pi * pf:
            k = -k
        cg, m, me = _magnetic_projection(ji, jf, k, second)
        for f, s in enumerate(final):
            for mask, x in angular.csf_magnetic_vector(s, m, keys):
                by_mask[mask].append((k, me, f, x / cg))
    # Final masks are few compared with the full set of magnetic pairs.
    # Index by spectator mask via a pair of missing occupied spinors.
    donors = {sum(q for a, k, q in s.pattern if (a, k) not in core) for s in final}
    if len(donors) != 1:
        raise ValueError("require a definite residual active count")
    sector = donors.pop()
    entries = defaultdict(lambda: defaultdict(float))
    for i, s in enumerate(initial):
        for mask, amp in angular.csf_magnetic_vector(s, ji, keys):
            missing = full & ~mask
            if missing.bit_count() != 1:
                raise ValueError("expected one core vacancy")
            h = missing.bit_length() - 1
            inner = [a for a in _bits(mask & full) if bits[a][:2] != bits[h][:2]]
            outer = list(_bits(mask & ~full))
            left = inner if sector else outer
            for ia, a in enumerate(left):
                for b in outer if sector == 1 else left[ia + 1 :]:
                    target = (mask ^ missing) ^ (1 << a) ^ (1 << b)
                    if target not in by_mask:
                        continue
                    sign = angular._ops_sign(
                        mask, ((h, True), (len(bits), True), (b, False), (a, False))
                    )
                    for k, me, f, weight in by_mask[target]:
                        row = f * len(initial) + i
                        fac = amp * weight * sign
                        for x, y, phase in ((a, b, 1), (b, a, -1)):
                            for rank, value in _angles(
                                bits[h][1:], bits[x][1:], bits[y][1:], k, me
                            ):
                                key = (bits[h][:2], bits[x][:2], bits[y][:2], rank)
                                entries[k][row, key] += phase * fac * value
    result = {}
    for k, values in entries.items():
        order = {key: i for i, key in enumerate(sorted({key for row, key in values}))}
        rows, cols, data = zip(
            *((r, order[key], v) for (r, key), v in values.items()), strict=True
        )
        layout = coo_matrix(
            (data, (rows, cols)), shape=(len(initial) * len(final), len(order))
        ).tocsr()
        result[k] = tuple(order), layout
    return result


class BoxMeasure:
    """Matrix-valued positive continuum on a finite orthonormal box ladder.

    Interpolate Gram matrices linearly in level index, never individual
    unsigned amplitudes. The convex combination preserves positivity
    and is invariant under eigenvector sign flips and CSF rotations.
    The real electron PV uses the same singular-subtraction convention
    as hole_self_energy.box_pv. Outputs are real electron PV and positive
    full width weights. A hole therefore takes the *negative* PV.
    """

    def __init__(self, energy):
        e = np.asarray(energy)
        if (
            e.ndim != 1
            or not np.isrealobj(e)
            or e.size < 5
            or not np.isfinite(e).all()
            or not e[0] > 0
            or not np.all(np.diff(e) > 0)
        ):
            raise ValueError("require a positive resolved ordered ladder")
        self.e = e.astype(float, copy=True)
        self.es = CubicSpline(np.arange(len(e)), e)

    def weights(self, threshold):
        if (
            not np.isscalar(threshold)
            or not np.isrealobj(threshold)
            or not self.e[1] < threshold < self.e[-2]
        ):
            raise ValueError("unresolved kinetic threshold")
        j = np.searchsorted(self.e, threshold)
        spline = self.es
        t = brentq(lambda u: spline(u) - threshold, j - 1, j)
        i = round(t)
        d = t - i
        v = spline(t, 1)
        seg = j - 1
        alpha = t - seg
        a = spline.c[0, seg]
        b = spline.c[1, seg] + 3 * a * (i - seg)
        slope = spline(i, 1) + d * (b + a * d)
        dprime = b + 2 * a * d
        if not v > 0 or not slope > 0 or not 0 <= alpha <= 1:
            raise ArithmeticError("unphysical local dispersion")
        rho = np.zeros(len(self.e))
        rho[seg : j + 1] = np.array([1 - alpha, alpha]) / v
        gap = self.e - threshold
        gap[i] = np.inf
        weights = 1 / gap
        u = np.pi * d
        cot = (
            -np.pi * u * (1 / 3 + u**2 / 45 + 2 * u**4 / 945)
            if abs(u) < 0.01
            else np.pi / np.tan(u) - 1 / d
        )
        weights[seg] -= 1 / v
        weights[j] += 1 / v
        weights[i] -= dprime / (slope * v)
        weights += rho * cot
        return weights, 2 * np.pi * rho
