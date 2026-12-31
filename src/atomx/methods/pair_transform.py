"""Batch exact two-virtual Slater transforms on equal-order B-splines."""

from itertools import combinations_with_replacement

import numba as nb
import numpy as np

from atomx.methods import compact_poles as cp
from atomx.methods import neutral_df
from atomx.numerics.bspline import convol


@nb.njit(cache=True)
def _near(strip, x, y):
    """Stream output diagonals once per rank for all source products."""
    order, _, _, n = strip.shape
    count = x.shape[1]
    b = order - 1
    density = np.zeros((n, 6 * b + 1, count))
    for i in range(n):
        for j in range(max(0, i - 3 * b), min(n, i + 3 * b + 1)):
            for a in range(count):
                density[i, j - i + 3 * b, a] = x[i, a] * y[j, a]
    out = np.zeros((n, 2 * b + 1, count))
    for r in range(n):
        for d in range(max(-b, -r), min(b + 1, n - r)):
            c = r + d
            row = out[r, d + b]
            for u in range(max(-b, -r), min(b + 1, n - r)):
                i = r + u
                left = min(r, i)
                for v in range(max(-b, -c), min(b + 1, n - c)):
                    j = c + v
                    w = strip[abs(u), abs(v), min(c, j) - left + 2 * b, left]
                    col = density[i, j - i + 3 * b]
                    for a in range(count):
                        row[a] += w * col[a]
    return out


@nb.njit(cache=True)
def _assemble(near, rising, falling, x, y):
    n, count = x.shape
    b = rising.shape[0] - 1
    matrices = np.empty((count // 4, 2 * n, 2 * n))
    for a in range(count):
        r0 = (a % 4 // 2) * n
        c0 = (a % 2) * n
        m = matrices[a // 4, r0 : r0 + n, c0 : c0 + n]
        fl = convol._moment_action(falling, x[:, a])
        rl = convol._moment_action(rising, x[:, a])
        fr = convol._moment_action(falling, y[:, a])
        rr = convol._moment_action(rising, y[:, a])
        for r in range(n):
            for c in range(r - b):
                m[r, c] = fl[r] * rr[c]
            for c in range(max(0, r - b), min(n, r + b + 1)):
                m[r, c] = near[r, c - r + b, a]
            for c in range(r + b + 1, n):
                m[r, c] = rl[r] * fr[c]
    return matrices


def matrices(pairs, k, cache):
    """Rows (P,Q) of the first leg, columns (P,Q) of the second."""
    w = cache.bsp_data
    if (
        not pairs
        or w["ksp"] != w["ksq"]
        or not np.array_equal(w["bsp_p"], w["bsp_q"])
        or not np.array_equal(w.get("tp", w["t"]), w["t"])
    ):
        raise ValueError("requires identical component splines")
    x = np.stack([v for a, _ in pairs for v in (a.p, a.p, a.q, a.q)]).T.copy()
    y = np.stack([v for _, a in pairs for v in (a.p, a.q, a.p, a.q)]).T.copy()
    if any(
        arr.dtype != np.float64
        or arr.shape != (w["ns"], 4 * len(pairs))
        or not np.isfinite(arr).all()
        for arr in (x, y)
    ):
        raise ValueError("invalid real orbital pairs")
    f = cache.get_coulomb_factors(k, "pppp")
    strip = convol._exchange_output_strip(*f, False)
    return _assemble(_near(strip, x, y), f[1], f[2], x, y)


def particles(labels, shells, stacks, cache):
    labels = tuple(labels)
    if (
        not labels
        or len(set(labels)) != len(labels)
        or not set(labels) <= shells.keys()
    ):
        raise ValueError("require unique occupied labels")
    columns = {k: np.vstack((p, q)) for k, (p, q, _) in stacks.items()}
    ranks = cp.mbpt._allowed_k_range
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
                for j in ks:
                    if j in ls:
                        plan.setdefault(j, {}).setdefault((a, b), {}).setdefault(
                            r, []
                        ).append(s)
                        key = tuple(sorted((r, s)))
                        last[key] = max(j, last.get(key, 0))
        for rs, j in last.items():
            close.setdefault(j, []).append((a, b, *rs))
    total = dict.fromkeys(labels, 0.0)
    tables = {}
    for j, tasks in sorted(plan.items()):
        mats = matrices([(shells[a], shells[b]) for a, b in tasks], j, cache)
        for ((a, b), jobs), mat in zip(tasks.items(), mats, strict=True):
            for r, partners in jobs.items():
                one = columns[r].T @ mat
                for s in partners:
                    tables.setdefault((a, b, r, s), {})[j] = one @ columns[s]
        for a, b, r, s in close[j]:
            direct = tables.pop((a, b, r, s), {})
            reverse = direct if r == s else tables.pop((a, b, s, r), {})
            w = cp.se._weights(
                shells[a].k,
                shells[b].k,
                r,
                s,
                direct,
                {k: v.T for k, v in reverse.items()},
                False,
            )
            delta = (
                stacks[r][2][:, None]
                + stacks[s][2][None, :]
                - shells[a].e
                - shells[b].e
            )
            if not np.all(delta > 1e-10):
                raise ValueError("nonpositive gap")
            part = -float(np.sum(w / delta)) * (abs(r) if r == s else 2 * abs(r))
            if a in total:
                total[a] += part
            if b in total and a != b:
                total[b] += part
        del mats
    if tables:
        raise ArithmeticError("unconsumed radial tables")
    return {a: v / (2 * abs(shells[a].k)) for a, v in total.items()}


def virtual_basis(result, lmax, cache):
    """Shared closed-shell V^N positive branch projected off occupied spinors."""
    if (
        type(lmax) is not int
        or lmax < 0
        or not result.converged
        or result.theory_level != cp.TheoryLevel.DIRAC_HARTREE_FOCK
        or getattr(result, "_nuclear_potential", None) is None
        or not cache.same_grid(result._bsp_data)
    ):
        raise ValueError("expected converged bare DF on the same grid")
    raw = result.orbitals_by_subshell()
    shells = {}
    for s in result.subshells:
        p, q, count = raw[s.n, s.kappa]
        e = result.orbital_energies[s.label]
        if count != 2 * abs(s.kappa) or count != s.occupation or not -np.inf < e < 0:
            raise ValueError("require bound closed shells")
        shells[s.label] = cp.se._Shell(p, q, s.kappa, e)
    kappas = [-1] + [k for l in range(1, lmax + 1) for k in (l, -l - 1)]
    fields = neutral_df.fields(
        result.Z, result._nuclear_potential, list(shells.values()), kappas, cache
    )
    stacks = {}
    gram = 0.0
    for k in kappas:
        H, S = fields.pop(k)
        occ, states = cp.mbpt._virtual_basis_from_fock(result, k, H, S, None, True)
        if (
            not states
            or not min(t[2] for t in states) > max(a.e for a in shells.values()) + 1e-10
        ):
            raise ValueError("unresolved occupied-virtual gap")
        vec = np.column_stack([np.r_[p, q] for p, q, _ in occ + states])
        err = np.max(np.abs(vec.T @ S @ vec - np.eye(vec.shape[1])))
        if not err < 1e-7:
            raise ArithmeticError("occupied/virtual metric")
        gram = max(gram, float(err))
        p, q, eps = zip(*states, strict=True)
        stacks[k] = (np.column_stack(p), np.column_stack(q), np.array(eps))
    return shells, stacks, gram


def removal_poles(result, labels, *, lmax):
    """Return poles, block sizes and Gram error on the full positive branch."""
    labels = tuple(labels)
    cache = convol.ConvolCache(result._bsp_data)
    shells, stacks, gram = virtual_basis(result, lmax, cache)
    pair = particles(labels, shells, stacks, cache)
    out = {}
    for label in labels:
        v = cp._holes(list(shells).index(label), list(shells.values()), stacks, cache)
        if not np.isfinite([pair[label], *v]).all():
            raise ArithmeticError("nonfinite pole")
        out[label] = cp.se.Pole(pair[label], *v)
    return out, {k: len(x[2]) for k, x in stacks.items()}, gram
