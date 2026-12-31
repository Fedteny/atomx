"""Exact equal-grid 2p1h projection with separate near and far support.

This opt-in path shares the closed-shell V^N solver and angular and 2h1p
conventions of pair_transform. The first radial transform is applied
directly to all positive-branch columns, without constructing a dense
2*ns by 2*ns exchange matrix for each occupied pair.
"""

from copy import copy
from functools import lru_cache
from itertools import combinations_with_replacement

import numba as nb
import numpy as np

from atomx.methods import pair_transform as pt
from atomx.methods.shared_df import EqualGridCache
from atomx.numerics.bspline import convol
from atomx.numerics.bspline.integrals import SampledNuclearPotential


@nb.njit(cache=True)
def _cell_strip(positive, negative, rising, falling, diagonal):
    """Prefix and suffix sums *within* each overlapping global product.

    A product (i,i+p) is supported in cells i+p-b,...,i. For right
    cell t the left cells split into <t, =t, >t. Accumulate the two
    sides separately to avoid subtracting nearly equal large moments.
    """
    order, n = rising.shape
    nv = positive.shape[1]
    b = order - 1
    pre = np.zeros((order, n, order))
    post = np.zeros_like(pre)
    for p in range(order):
        for i in range(n - p):
            u = v = 0.0
            for h in range(min(b - p, i) + 1):
                t = i - h
                post[p, i, h] = u
                if t < nv:
                    u += negative[h * order - h * (h - 1) // 2 + p, t]
            for h in range(min(b - p, i), -1, -1):
                t = i - h
                pre[p, i, h] = v
                if t < nv:
                    v += positive[h * order - h * (h - 1) // 2 + p, t]
    near = np.zeros((order, order, n, 2 * b + 1))
    for t in range(nv):
        for g in range(min(order, n - t)):
            j = t + g
            for q in range(min(order - g, n - j)):
                right = g * order - g * (g - 1) // 2 + q
                u, v = positive[right, t], negative[right, t]
                for p in range(order):
                    for i in range(max(0, j + q - b), min(n - p, j + b - p + 1)):
                        h = i - t
                        if h < 0:
                            value = rising[p, i] * v
                        elif h > b - p:
                            value = falling[p, i] * u
                        else:
                            left = h * order - h * (h - 1) // 2 + p
                            value = (
                                pre[p, i, h] * v
                                + diagonal[left, right, t]
                                + post[p, i, h] * u
                            )
                        near[p, q, i, j - i + b - p] += value
    return near


class ProjectionCache(EqualGridCache):
    """Private quadrature banks. Keep recombined sums out of the global cache."""

    def __init__(self, ws):
        super().__init__(ws)
        self._cache = {}

    def exchange_from_orbitals(
        self, k, itype, left, right, weights, *, distinct_sources=False
    ):
        # PP and QQ use the same lower triangle. PQ and QP both use
        # the complete strip. Operand order and signed weights stay in
        # the snapshot identity even when the geometric keys coincide.
        if itype not in ("pppp", "pqpq", "qqqq", "qpqp"):
            raise ValueError("invalid radial block")
        block = "pppp" if itype in ("pppp", "qqqq") else "qpqp"
        return super().exchange_from_orbitals(
            k, block, left, right, weights, distinct_sources=distinct_sources
        )

    def full_strip(self, k):
        # The exact forward/backward integral orientation used for QP
        # is also the orientation used in the two-virtual contraction.
        key = (k, "qpqp", "exchange_strip", False)
        if key not in self._cache:
            self._cache[key] = convol._exchange_output_strip(
                *self.get_coulomb_factors(k), False
            )
        return self._cache[key]

    def get_coulomb_factors(self, k, itype="pppp"):
        if itype not in ("pppp", "pqpq", "qqqq", "qpqp"):
            raise ValueError("invalid radial block")
        key = (k, "projection")
        if key not in self._cache:
            ws = self.bsp_data
            a, b, r, f = self._component_pair_moments(k, "p")
            diag = convol._triang_sym(
                ws["bsp_p"],
                ws["gr"],
                ws["grw"],
                ws["tp"],
                ws["nv"],
                ws["ksp"],
                ws["ns"],
                k,
            )
            self._cache[key] = (_cell_strip(a, b, r, f, diag), r, f, r, f)
        return self._cache[key]


@nb.njit(cache=True)
def _project(near, growing_a, decaying_a, growing_b, decaying_b, columns):
    """M_ab.T @ C_r, including both off-diagonal Dirac blocks.

    For left row i < j-b the radial kernel factors as u_a[i] v_b[j].
    The prefix includes both components of a. Reverse the traversal for
    i > j+b. Never subtract either tail from the overlapping strip.
    """
    n, width, _ = near.shape
    b = width // 2
    roots = columns.shape[1]
    out = np.zeros((2 * n, roots))
    prefix = np.zeros(roots)
    suffix = np.zeros(roots)
    for j in range(n):
        for i in range(max(0, j - b), min(n, j + b + 1)):
            pp, pq, qp, qq = near[i, j - i + b]
            for m in range(roots):
                out[j, m] += pp * columns[i, m] + qp * columns[i + n, m]
                out[n + j, m] += pq * columns[i, m] + qq * columns[i + n, m]
        i = j - b - 1
        if i >= 0:
            t = n - 1 - i
            u = n - 1 - j
            for m in range(roots):
                prefix[m] += (
                    growing_a[0, i] * columns[i, m]
                    + growing_a[1, i] * columns[n + i, m]
                )
                suffix[m] += (
                    decaying_a[0, t] * columns[t, m]
                    + decaying_a[1, t] * columns[n + t, m]
                )
                out[j, m] += decaying_b[0, j] * prefix[m]
                out[j + n, m] += decaying_b[1, j] * prefix[m]
                out[u, m] += growing_b[0, u] * suffix[m]
                out[u + n, m] += growing_b[1, u] * suffix[m]
    return out


def _rank_tables(tasks, shells, columns, rank, cache):
    """One overlapping strip, with moments shared by every occurrence of a shell."""
    factors = cache.get_coulomb_factors(rank)
    strip = cache.full_strip(rank)
    x = np.stack(
        [v for a, _ in tasks for v in (shells[a].p,) * 2 + (shells[a].q,) * 2], axis=1
    )
    y = np.stack([v for _, a in tasks for v in (shells[a].p, shells[a].q) * 2], axis=1)
    overlaps = pt._near(strip, x, y)
    moments = {}
    for i, ((a, b), jobs) in enumerate(tasks.items()):
        for h in (a, b):
            if h not in moments:
                moments[h] = tuple(
                    np.stack(
                        [
                            convol._moment_action(f, v)
                            for v in (shells[h].p, shells[h].q)
                        ]
                    )
                    for f in factors[1:3]
                )
        near = np.ascontiguousarray(overlaps[:, :, 4 * i : 4 * i + 4])
        for r, partners in jobs.items():
            if a == b and not any(s >= r for s in partners):
                continue
            one = _project(near, *moments[a], *moments[b], columns[r])
            for s in partners:
                if a == b and s < r:
                    continue
                yield (a, b, r, s), one.T @ columns[s]


def _schedule(labels, shells, stacks):
    """Release a pair as soon as both direct and exchange ranks are complete."""
    ranks = pt.cp.mbpt._allowed_k_range
    plan = {}
    close = {}
    for a, b in combinations_with_replacement(shells, 2):
        if a not in labels and b not in labels:
            continue
        if abs(shells[a].k) > abs(shells[b].k):
            a, b = b, a
        left = {r: ranks(shells[a].k, r) for r in stacks}
        right = {s: ranks(shells[b].k, s) for s in stacks}
        last = {}
        for r, ks in left.items():
            for s, ls in right.items():
                for k in ks:
                    if k in ls:
                        plan.setdefault(k, {}).setdefault((a, b), {}).setdefault(
                            r, []
                        ).append(s)
                        key = tuple(sorted((r, s)))
                        last[key] = max(k, last.get(key, 0))
        for rs, k in last.items():
            close.setdefault(k, []).append((a, b, *rs))
    return plan, close


@nb.njit(cache=True)
def _accumulate(table, factors, er, es, shift):
    """Contract J after the signed direct-minus-exchange sum, with one tile per row."""
    n = len(es)
    tmp = np.empty(n)
    strength = np.empty(n)
    value = 0.0
    for i in range(len(er)):
        strength.fill(0.0)
        for coeff in factors:
            tmp.fill(0.0)
            for k in range(len(table)):
                a = table[k]
                w = coeff[k]
                for j in range(n):
                    tmp[j] += a[i, j] * w
            for j in range(n):
                strength[j] += tmp[j] * tmp[j]
        for j in range(n):
            value += strength[j] / (er[i] + es[j] - shift)
    return value


@lru_cache(maxsize=2048)
def _coefficients(b, c, r, s, direct, exchange):
    """Signed J amplitudes on the unit multipoles in this block."""
    m = pt.cp.mbpt
    tb, tc, tr, ts = map(m.twoj_of_kappa, (b, c, r, s))
    unit = np.eye(len(direct) + len(exchange))
    d = {
        k: unit[i] * m.reduced_C_jj(b, r, k) * m.reduced_C_jj(c, s, k)
        for i, k in enumerate(direct)
    }
    e = {
        k: unit[len(direct) + i] * m.reduced_C_jj(b, s, k) * m.reduced_C_jj(c, r, k)
        for i, k in enumerate(exchange)
    }
    rows = []
    for j in range(max(abs(tb - tc), abs(tr - ts)), min(tb + tc, tr + ts) + 1, 2):
        a = m._recouple_table(tb, tc, tr, ts, j, d)
        x = m._recouple_table(tb, tc, ts, tr, j, e)
        rows.append(
            np.broadcast_to(
                (a - (-1) ** ((tr + ts - j) // 2) * x) * np.sqrt((j + 1) / (tr + 1)),
                unit.shape[1],
            )
        )
    factors = np.stack(rows)
    factors.setflags(write=False)
    return factors


def _strength(a, b, r, s, direct, exchange, er, es):
    if not er.min() + es.min() - (a.e + b.e) > 1e-10:
        raise ValueError("nonpositive particle gap")
    factors = _coefficients(a.k, b.k, r, s, tuple(direct), tuple(exchange))
    table = tuple(
        np.ascontiguousarray(v) for v in (*direct.values(), *exchange.values())
    )
    return _accumulate(table, factors, er, es, a.e + b.e)


def particles(labels, shells, stacks, cache):
    """Sum complete signed direct and exchange contributions for requested holes."""
    labels = tuple(labels)
    if (
        not labels
        or len(set(labels)) != len(labels)
        or not set(labels) <= shells.keys()
    ):
        raise ValueError("require unique occupied labels")
    if not isinstance(cache, ProjectionCache):
        raise ValueError("identical component spline grids required")
    n = cache.bsp_data["ns"]
    if (
        any(not a.k or not np.isfinite(a.e) for a in shells.values())
        or not stacks
        or any(
            v.dtype != np.float64 or v.shape != (n,) or not np.isfinite(v).all()
            for a in shells.values()
            for v in (a.p, a.q)
        )
    ):
        raise ValueError("invalid occupied spinors or empty virtual basis")
    columns = {}
    for r, (p, q, e) in stacks.items():
        if (
            not r
            or not e.size
            or e.ndim != 1
            or any(v.shape != (n, len(e)) for v in (p, q))
            or any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (p, q, e))
        ):
            raise ValueError("invalid virtual spinors")
        columns[r] = np.ascontiguousarray(np.vstack((p, q)))
    plan, close = _schedule(labels, shells, stacks)
    total = dict.fromkeys(labels, 0.0)
    tables = {}
    for rank, tasks in sorted(plan.items()):
        for key, value in _rank_tables(tasks, shells, columns, rank, cache):
            tables.setdefault(key, {})[rank] = value
        for a, b, r, s in close.get(rank, ()):
            direct = tables.pop((a, b, r, s), {})
            if r == s:
                exchange = {k: v.T for k, v in direct.items()}
            elif a == b:
                # Same two occupied spinors: M_aa is symmetric. Both
                # angular couplings still enter the antisymmetrization.
                exchange = direct
            else:
                exchange = {k: v.T for k, v in tables.pop((a, b, s, r), {}).items()}
            part = -_strength(
                shells[a], shells[b], r, s, direct, exchange, stacks[r][2], stacks[s][2]
            ) * (abs(r) if r == s else 2 * abs(r))
            if a in total:
                total[a] += part
            if b in total and a != b:
                total[b] += part
    if tables:
        raise ArithmeticError("unconsumed radial tables")
    return {a: v / (2 * abs(shells[a].k)) for a, v in total.items()}


def virtual_basis(result, lmax, cache):
    """Sample the finite nucleus once at every actual quadrature point."""
    if (
        not isinstance(cache, ProjectionCache)
        or cache.bsp_data is not result._bsp_data
        or not cache.same_grid(result._bsp_data)
    ):
        raise ValueError("require identical solver grid")
    if not result.converged or result._nuclear_potential is None:
        raise ValueError("require converged DF with nuclear potential")
    grid = cache.bsp_data["gr"]
    values = np.array([result._nuclear_potential(x) for x in grid.flat]).reshape(
        grid.shape
    )
    if not np.isfinite(values).all():
        raise ValueError("nonfinite nuclear potential")
    trial = copy(result)
    trial._nuclear_potential = SampledNuclearPotential(grid, values)
    return pt.virtual_basis(trial, lmax, cache)


def removal_poles(result, labels, *, lmax):
    """Untruncated positive branch in each requested angular block."""
    labels = tuple(labels)
    cache = ProjectionCache(result._bsp_data)
    shells, stacks, gram = virtual_basis(result, lmax, cache)
    pair = particles(labels, shells, stacks, cache)
    out = {}
    for label in labels:
        v = pt.cp._holes(
            list(shells).index(label), list(shells.values()), stacks, cache
        )
        if not np.isfinite([pair[label], *v]).all():
            raise ArithmeticError("nonfinite pole")
        out[label] = pt.cp.se.Pole(pair[label], *v)
    return out, {k: len(x[2]) for k, x in stacks.items()}, gram
