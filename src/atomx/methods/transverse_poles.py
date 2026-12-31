"""Static transverse exchange in closed-shell electron removal poles.

The particle and hole diagrams use the same positive V^N Dirac-Coulomb
spectrum. At each vertex retain the signed Coulomb + static Breit
amplitude. This is second order in that residual interaction, without
negative-energy intermediates, frequency dependence or crossed photons.
"""

from functools import lru_cache
from itertools import combinations_with_replacement

import numba as nb
import numpy as np

from atomx.angular.coefficients import reduced_C_jj
from atomx.angular.coefficients import twoj_of_kappa as tj
from atomx.corrections.dbsr_breit import _smu
from atomx.methods import compact_poles as cp
from atomx.methods import projected_poles as pp
from atomx.numerics.bspline import convol


@nb.njit(cache=True)
def _inner_first(basis, grid, weights, knots, rank):
    """Packed cell integral, first coordinate strictly inside second."""
    cells, points, order = basis.shape
    count = order * (order + 1) // 2
    nodes = order + rank // 2
    x, w = np.empty(nodes), np.empty(nodes)
    convol._gauss_legendre_01(nodes, x, w)
    result = np.empty((count, count, cells))
    v = np.empty(order)
    for cell in range(cells):
        start = cell + order - 1
        low = knots[start]
        inner = np.zeros((count, points))
        outer = np.empty((points, count))
        for m in range(points):
            r = grid[cell, m]
            span = r - low
            for t in range(nodes):
                u = low + span * x[t]
                convol._bsplvb_inplace(knots, order, u, start, v)
                scale = span * w[t] * (u / r) ** rank
                q = 0
                for i in range(order):
                    for j in range(i, order):
                        inner[q, m] += v[i] * v[j] * scale
                        q += 1
            q = 0
            for i in range(order):
                for j in range(i, order):
                    outer[m, q] = (
                        basis[cell, m, i] * basis[cell, m, j] * weights[cell, m] / r
                    )
                    q += 1
        result[:, :, cell] = inner @ outer
    return result


def _ordered(cache, h):
    """Both oriented triangles as distinct operators on spline products."""
    ws = cache.bsp_data
    a, b, r, f = cache._component_pair_moments(h, "p")
    d = _inner_first(ws["bsp_p"], ws["gr"], ws["grw"], ws["tp"], h)
    z = np.zeros_like(a)
    empty = np.zeros_like(r)
    args = (ws["nv"], ws["ksp"], ws["ksp"], ws["ns"])
    low = convol._assemble_near_rkb(a, b, z, z, d, *args)
    high = convol._assemble_near_rkb(z, z, a, b, d.swapaxes(0, 1), *args)
    return (low, r, empty, empty, f), (high, empty, f, r, empty)


@lru_cache(maxsize=16384)
def _weights(a, b, c, d):
    """SMU without the electric parity restriction on the photon rank K.

    Rows and columns are ordered by components of c,d respectively (P,Q).
    DBSR terms 0,2,4,6 use x1<x2 and 1,3,5,7 use x2<x1. Multiply
    by two reduced factors in the same phase convention as Coulomb.
    """
    answer = {}
    for k in range(
        max(abs(abs(a) - abs(c)), abs(abs(b) - abs(d))),
        min(abs(a) + abs(c), abs(b) + abs(d)),
    ):
        f = (reduced_C_jj(a, c, k) or reduced_C_jj(a, -c, k)) * (
            reduced_C_jj(b, d, k) or reduced_C_jj(b, -d, k)
        )
        for h in (k - 1, k, k + 1):
            w = _smu(a, b, c, d, k, h)
            if any(w):
                u = f * np.asarray(w)[[2, 6, 4, 0, 3, 7, 5, 1]].reshape(2, 4)
                u.setflags(write=False)
                answer.setdefault(h, []).append((k, u))
    return answer


def _split(w):
    """Each directed SMU block has rank at most one, including its parity zeros."""
    i = np.argmax(np.abs(w))
    if w[i] == 0:
        return np.zeros(2), np.zeros(2)
    matrix = w.reshape(2, 2)
    left, right = matrix[:, i % 2], matrix[i // 2] / w[i]
    if np.max(abs(np.outer(left, right) - matrix)) > 1e-13 * abs(w[i]):
        raise ArithmeticError("nonseparable transverse block")
    return left, right


def _transforms(tasks, shells, columns, h, ordered):
    """Apply both triangles to a whole band of virtual states at once."""
    x = np.stack(
        [v for a, _ in tasks for v in (shells[a].q,) * 2 + (shells[a].p,) * 2], axis=1
    )
    y = np.stack([v for _, b in tasks for v in (shells[b].q, shells[b].p) * 2], axis=1)
    low, high = [
        pp.pt._near(convol._exchange_output_strip(*bank, False), x, y)
        for bank in ordered
    ]
    r, f = ordered[0][1], ordered[0][4]
    moments = {}
    for i, ((a, b), jobs) in enumerate(tasks.items()):
        for key in (a, b):
            if key not in moments:
                moments[key] = tuple(
                    np.stack(
                        [
                            convol._moment_action(m, v)
                            for v in (shells[key].q, shells[key].p)
                        ]
                    )
                    for m in (r, f)
                )
        al, ah = moments[a]
        bl, bh = moments[b]
        u, v = (np.ascontiguousarray(m[:, :, 4 * i : 4 * i + 4]) for m in (low, high))
        for c, d in jobs:
            for k, (inner, outer) in _weights(shells[a].k, shells[b].k, c, d)[h]:
                l1, l2 = _split(inner)
                r1, r2 = _split(outer)
                band = u * inner + v * outer
                one = pp._project(
                    band,
                    al * l1[:, None],
                    ah * r1[:, None],
                    bl * r2[:, None],
                    bh * l2[:, None],
                    columns[c],
                )
                yield (a, b, c, d), k, one.T @ columns[d]


def _schedule(labels, shells, stacks):
    plan = {}
    close = {}
    for a, b in combinations_with_replacement(shells, 2):
        if a not in labels and b not in labels:
            continue
        if abs(shells[a].k) > abs(shells[b].k):
            a, b = b, a
        last = {}
        for r in stacks:
            for s in stacks:
                if a == b and r > s:
                    continue
                for h in _weights(shells[a].k, shells[b].k, r, s):
                    plan.setdefault(h, {}).setdefault((a, b), []).append((r, s))
                    key = tuple(sorted((r, s)))
                    last[key] = max(h, last.get(key, 0))
        for rs, h in last.items():
            close.setdefault(h, []).append((a, b, *rs))
    return plan, close


def _rows(a, b, c, d, direct, exchange):
    t, u, v, w = map(tj, (a, b, c, d))
    for j in range(max(abs(t - u), abs(v - w)), min(t + u, v + w) + 1, 2):
        y = cp.mbpt._recouple_table(t, u, v, w, j, direct)
        x = cp.mbpt._recouple_table(t, u, w, v, j, exchange)
        yield j, y - (-1) ** ((v + w - j) // 2) * x


@lru_cache(maxsize=16384)
def _coefficients(a, b, c, d, left, right):
    unit = np.eye(len(left) + len(right))
    direct = {k: unit[i] for i, k in enumerate(left)}
    exchange = {k: unit[len(left) + i] for i, k in enumerate(right)}
    return np.stack(
        [
            np.broadcast_to(y * np.sqrt(j + 1), unit.shape[1])
            for j, y in _rows(a, b, c, d, direct, exchange)
        ]
    )


def _coulomb(a, b, c, d, k):
    return reduced_C_jj(a, c, k) * reduced_C_jj(b, d, k)


def _add(table, k, value):
    if k in table:
        table[k] += value
    else:
        table[k] = value


def _mix(coulomb, breit, scale):
    if scale == 0:
        return coulomb
    return {
        k: coulomb.get(k, 0.0) + scale * breit.get(k, 0.0)
        for k in sorted(coulomb.keys() | breit.keys())
    }


def _finish(total, shells, stacks, tables, pair):
    a, b, r, s = pair
    direct = tables.pop(pair, {})
    if r == s:
        exchange = {k: v.T for k, v in direct.items()}
    elif a == b:
        exchange = direct
    else:
        exchange = {k: v.T for k, v in tables.pop((a, b, s, r), {}).items()}
    if not direct and not exchange:
        return
    x, y = shells[a], shells[b]
    factors = _coefficients(x.k, y.k, r, s, tuple(direct), tuple(exchange))
    if a == b:
        first = abs(tj(r) - tj(s)) // 2
        factors = factors[first % 2 :: 2]
    arrays = tuple(
        np.ascontiguousarray(t) for t in (*direct.values(), *exchange.values())
    )
    er, es = stacks[r][2], stacks[s][2]
    if not er.min() + es.min() - x.e - y.e > 1e-10:
        raise ValueError("nonpositive particle gap")
    value = -pp._accumulate(arrays, factors, er, es, x.e + y.e) / (1 + (r == s))
    for name in (a, b) if a != b else (a,):
        if name in total:
            total[name] += value / (2 * abs(shells[name].k))


def _particles(labels, shells, stacks, cache, banks):
    columns = {
        r: np.ascontiguousarray(np.vstack((p, q))) for r, (p, q, _) in stacks.items()
    }
    cplan, cclose = pp._schedule(labels, shells, stacks)
    bplan, bclose = _schedule(labels, shells, stacks)
    last = {p: h for h, pairs in cclose.items() for p in pairs}
    for h, pairs in bclose.items():
        for pair in pairs:
            last[pair] = max(last.get(pair, 0), h)
    close = {}
    for pair, h in last.items():
        close.setdefault(h, []).append(pair)
    total = {key: dict.fromkeys(labels, 0.0) for key in (0, 1, -1)}
    tables = {}
    magnetic = {}
    for h in sorted(cplan.keys() | bplan.keys()):
        if h in cplan:
            for key, table in pp._rank_tables(cplan[h], shells, columns, h, cache):
                a, b, c, d = key
                _add(
                    tables.setdefault(key, {}),
                    h,
                    _coulomb(shells[a].k, shells[b].k, c, d, h) * table,
                )
        if h in bplan:
            for key, k, table in _transforms(bplan[h], shells, columns, h, banks(h)):
                _add(magnetic.setdefault(key, {}), k, table)
        for pair in close.get(h, ()):
            a, b, r, s = pair
            keys = [pair] if r == s or a == b else [pair, (a, b, s, r)]
            parts = {key: (tables.pop(key, {}), magnetic.pop(key, {})) for key in keys}
            for sign, output in total.items():
                both = {key: _mix(*v, sign) for key, v in parts.items()}
                _finish(output, shells, stacks, both, pair)
    if tables or magnetic:
        raise ArithmeticError("unconsumed virtual pair")
    return total


def _source(x, y, factors):
    n, order = factors[1].shape[::-1]
    rho = convol._density_sym(x, y, n, order)
    band = convol._convol_case1_semiseparable_t(*factors, rho, n, order, order)
    mat = np.zeros((n, n))
    convol._banded_to_full_add(mat, band, n, order, 1.0)
    return mat


def _hole_tables(hole, shells, stacks, cache, banks):
    """Reduced direct elements <bc|V|hr> with an occupied source bh."""
    table = {}
    op, oq = (np.stack([getattr(v, n) for v in shells]) for n in ("p", "q"))
    for (i, k, r), values in cp._channels(hole, shells, stacks, cache).items():
        b = shells[i]
        for j, c in enumerate(shells):
            f = _coulomb(b.k, c.k, hole.k, r, k)
            if f:
                table.setdefault((i, j, r), {})[k] = values[j] * f
    magnetic = {}
    for i, b in enumerate(shells):
        tasks = {}
        for j, c in enumerate(shells):
            for r in stacks:
                for rank, items in _weights(b.k, c.k, hole.k, r).items():
                    tasks.setdefault(rank, {}).setdefault(r, []).append((j, items))
        for rank, jobs in tasks.items():
            # The contraction engine takes the fixed source as coordinate 2.
            columns = []
            for bank in reversed(banks(rank)):
                for x, y in ((b.q, hole.p), (b.p, hole.q)):
                    mat = _source(x, y, bank)
                    columns.extend([oq @ mat, op @ mat])
            t = np.stack(columns)
            for r, rows in jobs.items():
                p, q, _ = stacks[r]
                projections = np.empty((8, len(shells), len(p[0])))
                projections[::2] = t[::2] @ p
                projections[1::2] = t[1::2] @ q
                for j, items in rows:
                    out = magnetic.setdefault((i, j, r), {})
                    for k, weights in items:
                        _add(out, k, weights.ravel() @ projections[:, j])
    return table, magnetic


def _channel(b, c, h, r, d, x, same):
    """Full strength and mean-field amplitude trace over magnetic sublevels."""
    strength = trace = 0.0
    for j, y in _rows(b, c, h, r, d, x):
        if same and j % 4:
            continue
        strength += (j + 1) * y * y
        trace += (j + 1) * y
    gh, gr = 2 * abs(h), 2 * abs(r)
    return strength / (gh * (1 + same)), (gh**2 / (gh - 1) if same else gr) * (
        trace / (gh * gr)
    ) ** 2


def _holes(index, shells, stacks, tables, magnetic, sign):
    hole = shells[index]
    closed = opened = scalar = width = 0.0
    channels = 0
    for i, j in combinations_with_replacement(range(len(shells)), 2):
        if j == index:
            i, j = j, i
        b, c = shells[i], shells[j]
        threshold = b.e + c.e - hole.e
        for r, (_, _, e) in stacks.items():
            d = _mix(tables.get((i, j, r), {}), magnetic.get((i, j, r), {}), sign)
            x = _mix(tables.get((j, i, r), {}), magnetic.get((j, i, r), {}), sign)
            if not d and not x:
                continue
            w, tr = _channel(b.k, c.k, hole.k, r, d, x, i == j)
            if not np.any(w):
                continue
            delta = e - threshold
            if threshold > 0:
                pos = e > 0
                pv, gamma = cp.se.box_pv(e[pos], w[pos], threshold)
                width += gamma
                channels += 1
                opened += pv + np.sum(w[~pos] / delta[~pos])
            else:
                if np.any(abs(delta) < 1e-10):
                    raise ValueError("unresolved discrete resonance")
                closed += np.sum(w / delta)
                if i == index and c.k == r:
                    if np.any(tr > w + 1e-12):
                        raise ArithmeticError("trace exceeds strength")
                    scalar += np.sum(tr / delta)
    return float(closed), float(opened), float(scalar), float(width), channels


def removal_poles(result, labels, *, lmax):
    """Electron poles in Ha for Coulomb + sign * Breit, signs 0, 1 and -1.

    The negative sign is a diagnostic for interference, not a physical
    interaction. The box interpolation of an open-channel strength need
    not be quadratic in sign. Returns (poles[sign][label], counts, gram).

    Identical component splines, a bound closed parent and its own occupied
    complement are required. Subtract the trace only when the spherical
    response is already represented by explicit orbital relaxation.
    """
    labels = tuple(labels)
    cache = pp.ProjectionCache(result._bsp_data)
    shells, stacks, gram = pp.virtual_basis(result, lmax, cache)
    if (
        not labels
        or not set(labels) <= shells.keys()
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("require unique occupied hole labels")
    banks = lru_cache(maxsize=None)(lambda h: _ordered(cache, h))
    particle = _particles(labels, shells, stacks, cache, banks)
    out = {sign: {} for sign in particle}
    occupied = list(shells.values())
    for label in labels:
        i = list(shells).index(label)
        tables = _hole_tables(shells[label], occupied, stacks, cache, banks)
        for sign, values in particle.items():
            terms = _holes(i, occupied, stacks, *tables, sign)
            if not np.isfinite([values[label], *terms]).all():
                raise ArithmeticError("nonfinite pole")
            out[sign][label] = cp.se.Pole(values[label], *terms)
    return out, {k: len(x[2]) for k, x in stacks.items()}, gram
