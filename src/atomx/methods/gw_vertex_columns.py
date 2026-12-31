"""Subgap axial E1 variation of the G0 Wc self-energy for a 1s² parent.

The basis, P/Q metric and positive branch are those of spinor_gw.Reference.
For real frequencies use the two conjugate halves of the imaginary axis.
Only the perturbing operator, not the radial basis, selects external states.
"""

from dataclasses import dataclass

import numpy as np

from atomx.angular.coefficients import ckm, reduced_C_jj
from atomx.methods import rpa
from atomx.methods import spinor_gw as gw
from atomx.methods.gw_vertex import _contour
from atomx.numerics.radial_workspace import eval_orbital_pair


def _c(a, b, k, m=1, n=1):
    return ckm(int(a), int(m), int(b), int(n), int(k), int(m - n))


def _dipoles(ref):
    """D without its angular factor, for either orientation of each pair."""
    ws = ref.cache.bsp_data
    samples = np.array([eval_orbital_pair(p, q, ws) for p, q in ref.spinors])
    left = samples.reshape(len(samples), -1)
    right = (samples * (ws["gr"] * ws["grw"])).reshape(len(samples), -1)
    return left @ right.T


def _groups(ref):
    k = np.array([v[1] for v in ref.keys])
    return {int(a): np.flatnonzero(k == a) for a in np.unique(k)}


def _band(ref, x, y, n):
    spinors = np.concatenate([x, y]).reshape((-1, *ref.spinors.shape[1:]))
    t = np.arange(n)
    pairs = np.column_stack(
        (t if len(x) > 1 else t * 0, len(x) + (t if len(y) > 1 else t * 0))
    )
    return gw._density(spinors, pairs, ref.cache.bsp_data["ksp"])


def _mixed(ref, groups, d, particles, k, l, s, u):
    """Mixed density for ad_B P_l, B_ab=D_ab/(u-e_a+e_b), at Q=0.

    k and l are adjacent ranks. Both magnetic substates of 1s contribute.
    s is +1 for ph and -1 for hp. Opposite parity legs can be virtual
    or occupied; no cut on virtual energies or matrix elements.
    """
    out = []
    eps = ref.energies
    states = ref.spinors.reshape(len(ref.keys), -1)
    for p in dict.fromkeys(ref.keys[r][1] for r in particles):
        ids = np.array([r for r in particles if ref.keys[r][1] == p])
        h = np.array([0])
        left, right = (ids, h) if s == 1 else (h, ids)
        kl, kr = (p, -1) if s == 1 else (-1, p)
        dl = np.zeros_like(states[left])
        dr = np.zeros_like(states[right])
        for a, idx in groups.items():
            for bra in (True, False):
                if bra:
                    f = sum(
                        _c(a, kr, k, m, m) * _c(a, kl, 1, m, m) * _c(kl, kr, l, m, m)
                        for m in (-1, 1)
                    )
                    x, y = idx, left
                else:
                    f = -sum(
                        _c(kl, a, k, m, m) * _c(kr, a, 1, m, m) * _c(kl, kr, l, m, m)
                        for m in (-1, 1)
                    )
                    x, y = right, idx
                if not f:
                    continue
                den = u - eps[x, None] + eps[y]
                if np.any(
                    np.abs(den)
                    < 1e-11 * np.maximum(1, np.maximum(abs(eps[x, None]), abs(eps[y])))
                ):
                    raise ArithmeticError("coincident opposite-parity orbital poles")
                b = f * d[np.ix_(x, y)] / den
                if bra:
                    dl += b.T @ states[idx]
                else:
                    dr += b @ states[idx]
        out.append(
            _band(ref, dl, states[right], len(ids))
            + _band(ref, states[left], dr, len(ids))
        )
    if tuple(particles) != tuple(sorted(particles)):
        raise ValueError("unordered transition block")
    return np.concatenate(out)


@dataclass
class _Rank:
    particles: tuple
    rho: np.ndarray
    modes: np.ndarray
    omega: np.ndarray


def _rank(ref, k):
    data = gw._mode_fields(ref, k)
    if data is None:
        return _Rank(
            (),
            np.empty((0, 0)),
            np.empty((0, ref.cache.bsp_data["ns"] * ref.cache.bsp_data["ksp"])),
            np.empty(0),
        )
    rows, sol, modes, _ = data
    return _Rank(tuple(p for p, h in rows), ref.density(rows), modes, sol.omega)


def _pole(rank, nu):
    return 2 * rank.omega / (nu[:, None] ** 2 - rank.omega**2)


def _response(rank, density, nu, fields):
    """Screen a batch of pair charges at each quadrature node on the hole side."""
    bare = fields.T
    left = rank.modes @ density.T
    poles = _pole(rank, nu)

    def evaluate(hole):
        v = (poles[:, None, :] * (hole @ rank.modes.T)) @ left
        v += hole @ bare
        return v

    return evaluate


def _broadcast(rank, fields, rho, nu):
    """Accumulate a frequency-dependent electron-side source into band fields."""
    pole = _pole(rank, nu)
    interaction = rho @ rank.modes.T

    def apply(weights):
        first = weights.sum(0).real @ fields
        if not len(rank.omega):
            return first
        coeff = np.einsum("nam,nm->am", weights @ interaction, pole)
        return first + coeff.real @ rank.modes

    return apply


def _directional(ref, groups, d, nu, u, k, l, left, right):
    """Factors of W_k(v+u) δP_kl W_l(v), retained one rank pair at a time."""
    leftf = ref.cache.get_coulomb_factors(k)
    rightf = ref.cache.get_coulomb_factors(l)
    terms = []
    eps = ref.energies

    def add(x, y, s, v, delta):
        p = s / (v[:, None] - s * delta)
        on_bra = _broadcast(left, gw._fields(x, leftf), x, nu + u)
        on_ket = _response(right, y, nu, gw._fields(y, rightf))
        terms.append((on_bra, on_ket, p))

    for s in (1, -1):
        x = _mixed(ref, groups, d, right.particles, k, l, s, u)
        add(x, right.rho, s, nu, eps[list(right.particles)] - eps[0])
        if left.particles:
            # -ad_B(u)^T = ad_B(-u) for a real symmetric dipole.
            y = _mixed(ref, groups, d, left.particles, l, k, s, -u)
            add(left.rho, y, s, nu + u, eps[list(left.particles)] - eps[0])

    def project(hole, g):
        out = np.zeros_like(hole)
        for apply, evaluate, p in terms:
            out += apply(evaluate(hole) * p[:, None, :] * g[:, :, None])
        return out

    return project


def _hole(ref, ids):
    return ref.density([(0, int(a)) for a in ids])


def _line(ref, groups, k, left, d, nu, u, z, rows, weights):
    """Electron-line insertion summed over the intermediate spinor b."""
    eps = ref.energies
    poles = _pole(left, nu)
    gu = 1 / (z + u - nu[:, None] - eps[rows])
    for b, columns in groups.items():
        if not reduced_C_jj(-1, b, k) or not reduced_C_jj(ref.keys[rows[0]][1], b, 1):
            continue
        hb = _hole(ref, columns) @ left.modes.T
        g = 1 / (z - nu[:, None] - eps[columns])
        tmp = d[np.ix_(rows, columns)] @ (g[:, :, None] * hb)
        yield (
            b,
            np.einsum("nam,na,nm->am", tmp, gu, weights[:, None] * poles).real
            @ left.modes,
        )


def _apply(ref, ids, fields):
    """Each spinor a sees its own radial band. Contract a before projecting e."""
    ns = ref.spinors.shape[-1]
    t = fields.reshape(len(ids), ns, -1)
    x = ref.spinors[ids].transpose(1, 0, 2)
    y = np.einsum("ani,jan->jn", t[:, :, :1], x)
    for offset in range(1, t.shape[2]):
        v = t[:, :-offset, offset]
        y[:, offset:] += np.einsum("an,jan->jn", v, x[:, :, :-offset])
        y[:, :-offset] += np.einsum("an,jan->jn", v, x[:, :, offset:])
    return y.ravel()


def columns(ref, z, transfer, *, nodes=48, tile=24):
    """Return (pairs, line, screening) for real z and z+transfer in the DHF gap.

    Both corrections are signed *reduced* dipoles in bohr, column 1s to p.
    Add them to the bare operator only when the corresponding diagrams are
    absent in the rest of the response. No pole residues are implicit here.
    The line term differentiates G at fixed Wc; screening includes the two
    insertions in P and the full frequency dependence of both W factors.
    """
    if ref.occupied != ((1, -1),) or ref.lmax < 1:
        raise ValueError("expected 1s² and E1 virtuals")
    if not all(np.isscalar(t) and np.isrealobj(t) for t in (z, transfer)):
        raise ValueError("real scalar frequencies required")
    z, u = float(z), float(transfer)
    if type(tile) is not int or tile < 1:
        raise ValueError("positive orbital tile required")
    if not all(
        np.isrealobj(x)
        and np.isfinite(x)
        and ref.energies[0] < x < min(ref.energies[1:])
        for x in (z, z + u)
    ):
        raise ValueError("both frequencies must be real inside the electronic gap")
    mesh = [(v, 2 * c) for v, c in _contour(nodes) if v.imag > 0]
    nu = np.array([v for v, c in mesh])
    w = np.array([c for v, c in mesh])
    groups = _groups(ref)
    d = _dipoles(ref)
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    output = np.zeros((2, len(pairs)))
    ranks = [_rank(ref, l) for l in range(ref.lmax + 2)]
    orders = np.array([p[1] for p, h in pairs])
    if not np.array_equal(
        [ref.keys.index(p) for p, _ in pairs],
        np.concatenate([groups[k] for k in dict.fromkeys(orders)]),
    ):
        raise ValueError("unexpected E1 pair ordering")
    for l, right in enumerate(ranks[:-1]):
        for k in (l - 1, l + 1):
            if k < 0:
                continue
            left = ranks[k]
            project = _directional(ref, groups, d, nu, u, k, l, left, right)
            for a, ids in groups.items():
                if not reduced_C_jj(-1, a, l):
                    continue
                mvals = range(1 - 2 * abs(a), 2 * abs(a), 2)
                for start in range(0, len(ids), tile):
                    rows = ids[start : start + tile]
                    g = w[:, None] / (z - nu[:, None] - ref.energies[rows])
                    screen = _apply(ref, rows, project(_hole(ref, rows), g))
                    lines = [
                        (b, _apply(ref, rows, f))
                        for b, f in _line(ref, groups, k, left, d, nu, u, z, rows, w)
                    ]
                    for e in (1, -2):
                        if not reduced_C_jj(e, a, k):
                            continue
                        conversion = reduced_C_jj(e, -1, 1) / _c(e, -1, 1)
                        idx = np.flatnonzero(orders == e)
                        x = ref.spinors[groups[e]].reshape(len(idx), -1)
                        # For adjacent ranks, the ratio of C(KQ, L-Q|10)
                        # to its Q=0 value (including the conjugate leg
                        # phase) is sqrt(1-Q²/max(K,L)²).
                        factor = sum(
                            _c(e, a, k, 1, m)
                            * _c(-1, a, l, 1, m)
                            * np.sqrt(1 - ((1 - m) / (2 * max(k, l))) ** 2)
                            for m in mvals
                            if abs(1 - m) <= 2 * min(k, l)
                        )
                        output[1, idx] += conversion * factor * (x @ screen)
                        for b, line in lines:
                            weight = sum(
                                _c(e, a, k, 1, m)
                                * _c(-1, b, k, 1, m)
                                * _c(a, b, 1, m, m)
                                for m in mvals
                                if abs(m) < 2 * abs(b)
                            )
                            output[0, idx] += conversion * weight * (x @ line)
    if not np.isfinite(output).all():
        raise ArithmeticError("nonfinite projected vertex")
    return pairs, output[0], output[1]
