"""Magnetic vacancy response omitted by an n-kappa donor exclusion.

Use only for occupations consisting of one core hole and two active
electrons. The reference is a spherical field with the scalar part of
the hole already included. The result is an additional *amplitude*,
never a separately additive strength.
"""

from collections import defaultdict

from scipy.sparse import coo_matrix

from atomx.angular import csf_hamiltonian as ang
from atomx.angular.recoupling import l_of_kappa
from atomx.methods import mbpt
from atomx.properties.transitions import correlated_decay as base


def completion(initial, final, core, *, second=False):
    """Traceless same-shell donor vertex in the existing CSF orientation.

    Returns the same sparse layout as correlated_decay.vertices. Only
    residual sectors with at least one active electron can have a core
    donor with the n-kappa identity of the vacancy. The normal-ordered
    external hole is restored *before* either donor is removed.
    """
    if not initial or not final or len(set(core)) != len(core):
        raise ValueError("need initial, final and distinct core")
    ji, jf = initial[0].total_J2, final[0].total_J2
    pi, pf = base._parity(initial[0]), base._parity(final[0])
    nc = sum(2 * abs(k) for _, k in core)
    for group, j, p, count in ((initial, ji, pi, nc + 1), (final, jf, pf, nc)):
        if any(
            (s.total_J2, base._parity(s), sum(q for _, _, q in s.pattern))
            != (j, p, count)
            for s in group
        ):
            raise ValueError("mixed angular sectors or electron counts")
    totals = {sum(q for n, k, q in s.pattern if (n, k) not in core) for s in final}
    if len(totals) != 1:
        raise ValueError("mixed residual active counts")
    sector = totals.pop()
    if sector == 0:
        return {}
    if sector not in (1, 2):
        raise ValueError("unexpected residual sector")
    keys = tuple(
        sorted(
            set(core) | {(n, k) for s in (*initial, *final) for n, k, _ in s.pattern}
        )
    )
    bits = [(a, k, m) for a, k in keys for m in range(1 - 2 * abs(k), 2 * abs(k), 2)]
    full = sum(1 << i for i, b in enumerate(bits) if b[:2] in core)
    by_mask = defaultdict(list)
    for je in range(abs(ji - jf), ji + jf + 1, 2):
        k = (je + 1) // 2
        if (-1) ** l_of_kappa(k) != pi * pf:
            k = -k
        cg, m, me = base._magnetic_projection(ji, jf, k, second)
        for f, s in enumerate(final):
            for mask, x in ang.csf_magnetic_vector(s, m, keys):
                by_mask[mask].append((k, me, f, x / cg))
    entries = defaultdict(lambda: defaultdict(float))
    for i, s in enumerate(initial):
        for mask, amp in ang.csf_magnetic_vector(s, ji, keys):
            missing = full & ~mask
            if missing.bit_count() != 1 or (mask & ~full).bit_count() != 2:
                raise ValueError("require one vacancy with two active electrons")
            ih = missing.bit_length() - 1
            h = bits[ih][:2]
            mh = bits[ih][2]
            gh = 2 * abs(h[1])
            # a belongs to the vacancy n-kappa shell. Include its missing
            # substate. Its Wick contraction is a single-particle amplitude.
            for a in base._bits(full):
                if bits[a][:2] != h:
                    continue
                donors = full if sector == 2 else mask & ~full
                for b in base._bits(donors):
                    other = bits[b][:2]
                    same = other == h
                    if same and b <= a:
                        continue
                    target = (mask | missing) ^ (1 << a) ^ (1 << b)
                    if target not in by_mask:
                        continue
                    sign = -ang._ops_sign(
                        mask, ((len(bits), True), (b, False), (a, False), (ih, True))
                    )
                    for k, me, f, weight in by_mask[target]:
                        row = f * len(initial) + i
                        factor = sign * amp * weight
                        for x, y, sgn in ((a, b, 1), (b, a, -1)):
                            u, v = bits[x][:2], bits[y][:2]
                            for j, w in base._angles(
                                (h[1], mh), bits[x][1:], bits[y][1:], k, me
                            ):
                                entries[k][row, (h, u, v, j)] += sgn * factor * w
                            if x != ih or (k, me) != bits[y][1:]:
                                continue
                            # Orthogonal projection off the spherical trace
                            # in the external magnetic substates. For h,h
                            # only g_h-1 partners remain after Pauli exclusion.
                            scale = sgn * factor * (gh / (gh - 1) if same else 1.0)
                            entries[k][row, (h, h, v, 0)] -= scale
                            for j in mbpt._allowed_k_range(h[1], k):
                                coeff = mbpt.exchange_lambda(h[1], k, j) / (
                                    gh * 2 * abs(k)
                                )
                                entries[k][row, (h, v, h, j)] += scale * coeff
    result = {}
    for k, items in entries.items():
        order = {key: i for i, key in enumerate(sorted({key for row, key in items}))}
        r, c, d = zip(
            *((r, order[key], x) for (r, key), x in items.items()), strict=True
        )
        result[k] = (
            tuple(order),
            coo_matrix(
                (d, (r, c)), shape=(len(initial) * len(final), len(order))
            ).tocsr(),
        )
    return result
