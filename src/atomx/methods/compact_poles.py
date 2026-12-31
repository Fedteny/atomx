"""Closed-shell Coulomb removal poles with shared radial projections.

Same self-energy and continuum conventions as hole_self_energy. There is
no orbital-energy cutoff here. All positive-branch orbitals in each
requested angular block are retained. The two-particle and two-hole
terms use different contractions of the same Coulomb tensor.
"""

from itertools import combinations_with_replacement

import numpy as np

from atomx.methods import hole_self_energy as se
from atomx.methods import mbpt
from atomx.numerics.bspline import convol
from atomx.types import TheoryLevel


def _potential(a, b, k, cache):
    """Multipole potential of transition density (P_a P_b + Q_a Q_b)."""
    ws = cache.bsp_data
    n = ws["ns"]
    sources = {
        "p": convol._density_sym(a.p, b.p, n, ws["ksp"]),
        "q": convol._density_sym(a.q, b.q, n, ws["ksq"]),
    }
    result = []
    for x in ("p", "q"):
        order = ws["ks" + x]
        band = np.zeros((n, order))
        for y, rho in sources.items():
            factors = cache.get_coulomb_factors(k, x + y + x + y)
            band += convol._convol_case1_semiseparable_t(
                *factors, rho, n, order, ws["ks" + y]
            )
        mat = np.zeros((n, n))
        convol._banded_to_full_add(mat, band, n, order, 1.0)
        result.append(mat)
    return result


def _particle_pair(a, b, stacks, columns, cache):
    """Unaveraged sum over unordered virtual pairs for two distinguished legs.

    Project the first slot once per (rank, kappa_r), independent of
    kappa_s and total J. No symmetry of the fixed *bra* is assumed.
    """
    ranks = mbpt._allowed_k_range
    left = {r: ranks(a.k, r) for r in stacks}
    right = {s: ranks(b.k, s) for s in stacks}
    # Radial tables are only needed when both reduced elements exist.
    # Group by rank and throw out its matrix after both transforms.
    tables = {}
    for k in sorted({k for values in left.values() for k in values}):
        partners = [s for s, ks in right.items() if k in ks]
        if not partners:
            continue
        pp, qq, pq, qp = mbpt.build_slater_rk_bilinear(
            a.p, a.q, b.p, b.q, cache.bsp_data, k, cache=cache, factored=True
        )
        mat = np.block([[pp, pq], [qp, qq]])
        for r, ks in left.items():
            if k not in ks:
                continue
            one = columns[r].T @ mat
            for s in partners:
                tables.setdefault((r, s), {})[k] = one @ columns[s]
    total = 0.0
    for r, s in combinations_with_replacement(stacks, 2):
        direct = tables.get((r, s), {})
        reverse = tables.get((s, r), {})
        if not direct and not reverse:
            continue
        # _weights averages the third leg. Undo this average before
        # returning a pair contribution; the caller averages the hole.
        w = se._weights(
            a.k, b.k, r, s, direct, {k: v.T for k, v in reverse.items()}, False
        )
        er, es = stacks[r][2], stacks[s][2]
        delta = er[:, None] + es[None, :] - a.e - b.e
        if not np.all(delta > 1e-10):
            raise ValueError("nonpositive particle energy gap")
        # Full square on a same-kappa block counts the off-diagonal
        # twice. Its half weight also supplies 1/(1+delta_ij) on i=j.
        total -= float(np.sum(w / delta)) * (abs(r) if r == s else 2 * abs(r))
    return total


def _channels(h, shells, stacks, cache):
    """2h1p radial tables via signed one-body fields instead of exchange matrices."""
    op = np.column_stack([s.p for s in shells])
    oq = np.column_stack([s.q for s in shells])
    ranks = mbpt._allowed_k_range
    table = {}
    for ib, b in enumerate(shells):
        for k in ranks(h.k, b.k):
            p, q = _potential(h, b, k, cache)
            lp, lq = op.T @ p, oq.T @ q
            for r, (vp, vq, _) in stacks.items():
                if any(k in ranks(c.k, r) for c in shells):
                    table[ib, k, r] = lp @ vp + lq @ vq
    return table


def _holes(index, shells, stacks, cache):
    h = shells[index]
    table = _channels(h, shells, stacks, cache)
    closed = opened = scalar = width = 0.0
    channels = 0
    ranks = mbpt._allowed_k_range
    for ib, ic in combinations_with_replacement(range(len(shells)), 2):
        b, c = shells[ib], shells[ic]
        threshold = b.e + c.e - h.e
        for r, (_, _, e) in stacks.items():
            d = {k: table[ib, k, r][ic] for k in ranks(b.k, h.k) if k in ranks(c.k, r)}
            x = {k: table[ic, k, r][ib] for k in ranks(c.k, h.k) if k in ranks(b.k, r)}
            if not d and not x:
                continue
            w = se._weights(b.k, c.k, h.k, r, d, x, ib == ic)
            if not np.any(w):
                continue
            if threshold > 0:
                pos = e > 0
                pv, gamma = se.box_pv(e[pos], w[pos], threshold)
                width += gamma
                channels += 1
                delta = e[~pos] - threshold
                if np.any(abs(delta) < 1e-10):
                    raise ValueError("unresolved discrete resonance")
                opened += pv + np.sum(w[~pos] / delta)
            else:
                delta = e - threshold
                if np.any(abs(delta) < 1e-10):
                    raise ValueError("unresolved discrete resonance")
                closed += np.sum(w / delta)
                if (index == ib and c.k == r) or (index == ic and b.k == r):
                    direct, exch = (d, x) if index == ib else (x, d)
                    trace = se._scalar(h.k, r, direct, exch, ib == ic)
                    if np.any(trace > w + 1e-12):
                        raise ArithmeticError("trace exceeds full strength")
                    scalar += np.sum(trace / delta)
    return float(closed), float(opened), float(scalar), float(width), channels


def virtual_basis(result, lmax, cache):
    """Shared closed-shell V^N positive branch projected off occupied spinors."""
    if (
        type(lmax) is not int
        or lmax < 0
        or not result.converged
        or result.theory_level != TheoryLevel.DIRAC_HARTREE_FOCK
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
        shells[s.label] = se._Shell(p, q, s.kappa, e)
    kappas = [-1] + [k for l in range(1, lmax + 1) for k in (l, -l - 1)]
    fields = mbpt._build_closed_shell_focks(
        result, kappas, cache=cache, potential_mode="VN", factored_exchange=True
    )
    stacks = {}
    gram = 0.0
    for k in kappas:
        H, S = fields.pop(k)
        occ, states = mbpt._virtual_basis_from_fock(result, k, H, S, None, True)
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


def particles(labels, shells, stacks, cache):
    """Evaluate the 2p1h contribution for each hole with one sum per occupied pair."""
    labels = tuple(labels)
    if (
        not labels
        or len(set(labels)) != len(labels)
        or not set(labels) <= shells.keys()
    ):
        raise ValueError("expected unique occupied labels")
    columns = {r: np.vstack((p, q)) for r, (p, q, _) in stacks.items()}
    total = dict.fromkeys(labels, 0.0)
    for a, b in combinations_with_replacement(shells, 2):
        if a not in total and b not in total:
            continue
        # Put the lower-j orbital on the first, reused projection.
        left, right = sorted((shells[a], shells[b]), key=lambda v: abs(v.k))
        pair = _particle_pair(left, right, stacks, columns, cache)
        if a in total:
            total[a] += pair
        if b in total and a != b:
            total[b] += pair
    return {a: v / (2 * abs(shells[a].k)) for a, v in total.items()}


def removal_poles(result, labels, *, lmax):
    """Return poles, block sizes and Gram error on the full positive branch."""
    labels = tuple(labels)
    cache = convol.ConvolCache(result._bsp_data)
    shells, stacks, gram = virtual_basis(result, lmax, cache)
    pair = particles(labels, shells, stacks, cache)
    out = {}
    for label in labels:
        v = _holes(list(shells).index(label), list(shells.values()), stacks, cache)
        if not np.isfinite([pair[label], *v]).all():
            raise ArithmeticError("nonfinite pole")
        out[label] = se.Pole(pair[label], *v)
    return out, {k: len(x[2]) for k, x in stacks.items()}, gram
