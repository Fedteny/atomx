"""Same-projector Breit, recoil and model QED for the He-like 1s² response.

The even 0+ and odd 1- blocks use pair_dyson conventions. Hamiltonians
are rediagonalized after each increment. No mean-field Breit or radiative
operator may already be present in the input Hamiltonian.
"""

from itertools import combinations_with_replacement

import numba as nb
import numpy as np
from scipy import linalg as la

from atomx.corrections import qed, recoil, specific_recoil
from atomx.corrections.qedmod import wk
from atomx.methods import pair_dyson as pair
from atomx.methods import transverse_poles as trans
from atomx.numerics.bspline import convol


@nb.njit(cache=True)
def _kernel(near, up, down, rise, fall):
    """Expand the two far moment products and the overlapping spline strip."""
    order, ns = up.shape
    kernel = np.zeros((ns * order, ns * order))
    for i in range(ns):
        for a in range(min(ns - i, order)):
            low = i + a - order + 1
            for j in range(ns):
                for b in range(min(ns - j, order)):
                    if j < low:
                        u = down[a, i] * rise[b, j]
                    elif j + b >= i + order:
                        u = up[a, i] * fall[b, j]
                    else:
                        u = near[a, b, i, j - low]
                    kernel[i * order + a, j * order + b] = u
    return kernel


@nb.njit(cache=True)
def _current(x, y, order):
    """Directed radial products Q_a P_c and P_a Q_c in DBSR order."""
    n, _, ns = x.shape
    v = np.zeros((2, n, n, ns, order))
    for k in range(2):
        for i in range(n):
            for j in range(n):
                convol._accumulate_density_sym(
                    v[k, i, j], x[i, 1 - k], y[j, k], ns, order, 1.0
                )
    return v.reshape(2 * n * n, ns * order)


def _apply(terms, kernel, rho, tile):
    """Block overlap strip with exact far moment contributions for every RHS."""
    if tile is None:
        return rho @ kernel.T
    _, up, down, rise, fall = terms
    order, n = up.shape
    x = rho.reshape(len(rho), n, order)
    prefix = np.cumsum(np.einsum("iaj,ja->ia", x, rise), axis=1)
    suffix = np.cumsum(np.einsum("iaj,ja->ia", x, fall)[:, ::-1], axis=1)[:, ::-1]
    out = np.empty_like(rho, order="C")
    for i in range(0, n, tile):
        e = min(n, i + tile)
        lo = max(0, i - order + 1)
        hi = min(n, e + order - 1)
        dst = slice(i * order, e * order)
        src = slice(lo * order, hi * order)
        out[:, dst] = rho[:, src] @ kernel[dst, src].T
        if lo:
            out[:, dst] += prefix[:, lo - 1, None] * down[:, i:e].T.ravel()
        if hi < n:
            out[:, dst] += suffix[:, hi, None] * up[:, i:e].T.ravel()
    return out


def _breit_weights(a, b, c, d, j):
    """Recouple all angular ranks before contracting each directed triangle."""
    js = tuple(pair.rpa.twoj(x) for x in (a, b, c, d))
    for rank, terms in trans._weights(a, b, c, d).items():
        weights = pair.mbpt._recouple_table(*js, 2 * j, dict(terms))
        if np.any(weights):
            yield rank, weights.reshape(2, 2, 2)


def _plans(channels, j):
    plans = {}
    for ij in combinations_with_replacement(range(len(channels)), 2):
        a, b = channels[ij[0]]
        r, s = channels[ij[1]]
        for exchange, (c, d) in enumerate(((r, s), (s, r))):
            if r == s and exchange:
                continue
            for h, w in _breit_weights(a, b, c, d, j):
                plans.setdefault(h, {}).setdefault((b, d), []).append(
                    ((a, c), ij, exchange, w)
                )
    return plans


def _add(out, channels, ij, n, j, exchange, product):
    i, b = ij
    c, d = channels[b]
    x = product.reshape(n, n, n, n).transpose(0, 2, 1, 3)
    if not j:
        # c==d; one angular calculation supplies both radial orders.
        u, v = np.triu_indices(n)
        s = 1 / np.sqrt(1.0 + (u == v))
        y = x[u, v]
        value = (y[:, u, v] + y[:, v, u]) * s[:, None] * s
    else:
        if exchange:
            x = -((-1) ** (abs(c) + abs(d) - 1 - j)) * x.swapaxes(2, 3)
        value = x.reshape((n * n,) * 2)
    m = len(value)
    out[i * m : (i + 1) * m, b * m : (b + 1) * m] += value


def _finish(mat, blocks):
    m = len(mat) // blocks
    for i in range(blocks):
        a = slice(i * m, (i + 1) * m)
        b = slice((i + 1) * m, None)
        if not np.allclose(mat[a, a], mat[a, a].T, atol=2e-10, rtol=1e-12):
            raise ArithmeticError("asymmetric pair action")
        mat[b, a] = mat[a, b].T


def _magnetic(f, spin, channels, j, dim, tile=6):
    """Full static transverse photon, both ordered radial triangles."""
    n = len(spin[-1])
    m = n * n
    order = f.cache.bsp_data["ksp"]
    mat = np.zeros((dim, dim))
    for h, tasks in _plans(channels, j).items():
        # The second triangle is the exact transpose on the shared P/Q grid.
        low, high = trans._ordered(f.cache, h)
        kernel = _kernel(*low)
        current = {}
        for (b, d), jobs in tasks.items():
            right = _current(spin[b], spin[d], order)
            field = np.vstack(
                [_apply(low, kernel, right, tile), _apply(high, kernel.T, right, tile)]
            ).reshape((2, 2, m, -1))
            for (a, c), ij, ex, w in jobs:
                if (a, c) not in current:
                    current[a, c] = _current(spin[a], spin[c], order)
                left = current[a, c]
                y = np.einsum("hij,hjxy->ixy", w, field, optimize=True)
                # Sum matching current components only.
                product = (
                    left.reshape(2, m, -1)[0] @ y[0].T
                    + left.reshape(2, m, -1)[1] @ y[1].T
                )
                _add(mat, channels, ij, n, j, ex, product)
    _finish(mat, len(channels))
    return mat


def _skew(v):
    """Enforce the integrated-by-parts Vinti form before taking products."""
    # Both radial orderings are available. Check the zero surface term
    # before combining them, especially for stiff high box orbitals.
    if not la.norm(v + v.T) <= 1e-12 * max(1.0, la.norm(v)):
        raise ArithmeticError("recoil surface term does not vanish")
    return (v - v.T) * 0.5


def _sms(f, spin, channels, j, dim):
    """Specific mass shift, including both orientations of SMS2 and SMS3."""
    n = len(spin[-1])
    mat = np.zeros((dim, dim))
    orbitals = [(p, q, k) for k, rows in spin.items() for p, q in rows]
    blocks = {k: slice(i * n, (i + 1) * n) for i, k in enumerate(spin)}
    v, w = specific_recoil.recoil_radial_matrices(
        orbitals, f.cache.bsp_data, Z=f.nuclear_charge
    )
    v, w = _skew(v), _skew(w)
    for ij in combinations_with_replacement(range(len(channels)), 2):
        a, b = channels[ij[0]]
        r, s = channels[ij[1]]
        for ex, (c, d) in enumerate(((r, s), (s, r))):
            if r == s and ex:
                continue
            factor = pair._coefficient(a, b, c, d, j, 1)
            if not factor:
                continue
            x = blocks[a], blocks[c]
            y = blocks[b], blocks[d]
            product = -0.5 * factor * (np.outer(v[x], w[y]) + np.outer(w[x], v[y]))
            _add(mat, channels, ij, n, j, ex, product)
    _finish(mat, len(channels))
    return mat


def _one_body(blocks, channels, j, dim):
    n = len(blocks[-1])
    mat = np.zeros((dim, dim))
    for i, (a, b) in enumerate(channels):
        value = np.kron(blocks[a], np.eye(n)) + np.kron(np.eye(n), blocks[b])
        if not j:
            row, col = np.triu_indices(n)
            norm = 1 / np.sqrt(1.0 + (row == col))
            tensor = value.reshape((n,) * 4)[row, col]
            value = (tensor[:, row, col] + tensor[:, col, row]) * norm[:, None] * norm
        m = len(value)
        mat[i * m : (i + 1) * m, i * m : (i + 1) * m] = value
    return mat


def _radiative(f, spin, method):
    """Point-nucleus SE operator in s,p,d and point VP for all kappa."""
    z, ws = f.nuclear_charge, f.cache.bsp_data
    orbitals = [(p, q, k) for k, rows in spin.items() for p, q in rows]

    def potential(r):
        return qed.uehling_potential(r, z) + wk.V_wichmann_kroll_fmn(r, z)

    vp = qed.short_range_radial_matrix(orbitals, ws, potential)
    se = qed.get_backend(method).radial_matrix(orbitals, ws, z)
    n = len(spin[-1])
    v = se + vp
    return {k: v[i * n : (i + 1) * n, i * n : (i + 1) * n] for i, k in enumerate(spin)}


def _electric(f, spin, h, j, tile=6):
    """Batched counterpart to pair_dyson._build over the same radial products."""
    n = len(spin[-1])
    channels = pair._channels(list(spin), j)
    dim = len(channels) * (n * n if j else n * (n + 1) // 2)
    out = _one_body(h, channels, j, dim)
    idx = np.arange(n * n)
    pairs = np.column_stack((idx // n, n + idx % n))
    for k in range(2 * f.lmax + 1):
        terms = f.cache.get_coulomb_factors(k)
        kernel = _kernel(*terms)
        rho = {}
        fields = {}
        for ij in combinations_with_replacement(range(len(channels)), 2):
            a, b = channels[ij[0]]
            r, s = channels[ij[1]]
            for ex, (c, d) in enumerate(((r, s), (s, r))):
                if ex and r == s:
                    continue
                scale = pair._coefficient(a, b, c, d, j, k)
                if not scale:
                    continue
                for left, right in ((a, c), (b, d)):
                    if (left, right) not in rho:
                        rho[left, right] = pair.gw._density(
                            np.concatenate((spin[left], spin[right])),
                            pairs,
                            f.cache.bsp_data["ksp"],
                        )
                if (b, d) not in fields:
                    fields[b, d] = _apply(terms, kernel, rho[b, d], tile)
                product = (rho[a, c] @ fields[b, d].T) * scale
                _add(out, channels, ij, n, j, ex, product)
    _finish(out, len(channels))
    return channels, out


def _state(f, spin, channels, ham, shift, primary):
    e, g, r0 = pair._lowest(ham[0], 1, shift)
    d = pair._dipole(f, spin, *channels, g[:, 0])
    t = ham[1].copy()
    t[np.diag_indices_from(t)] -= e[0]
    omega, x, r1 = pair._lowest(t, 4, 0.0)
    amplitude = d @ x
    strength = 2 / 3 * omega * amplitude**2
    return dict(
        ground=float(e[0]),
        upper=omega + e[0],
        omega=omega,
        strength=strength,
        primary_weight=np.sum(x[primary] ** 2, axis=0),
        primary_strength=2 / 3 * omega * (d[primary] @ x[primary]) ** 2,
        fsum=2 / 3 * d @ t @ d,
        alpha=2 / 3 * d @ la.solve(t, d, assume_a="pos"),
        residual=max(float(r0), float(r1)),
    )


def solve(
    result,
    *,
    nuclear_mass_me,
    lmax=5,
    radial=14,
    se_method="shabaev",
    tile=6,
    max_bytes=2**31,
):
    """Return paired DC, Breit, recoil and radiative spectra in Hartree.

    Use a bare closed-shell Dirac–Fock 1s² result. Static Breit is included
    throughout the CI, recoil is point-Coulomb NMS + SMS through Breit order,
    and QED is the point-nucleus Shabaev model SE for s,p,d plus Uehling
    and Wichmann–Kroll VP. The explicit shabaev_local control has no nonlocal
    self-energy projector. This is not a bound-state QED treatment of the
    two-electron diagrams. The E1 operator is the bare length dipole.
    Set tile=None for the unfactored radial action. Returns the positive
    reference and ordered stage records. Roots are energy ordered.
    """
    if tile is not None and (type(tile) is not int or tile < 1):
        raise ValueError("positive tile or None for the full radial kernel")
    if type(radial) is not int or radial < 6 or type(lmax) is not int or lmax < 1:
        raise ValueError("require radial>=6 and lmax>=1")
    if se_method not in ("shabaev", "shabaev_local") or (
        se_method == "shabaev" and result.Z < 3
    ):
        raise ValueError("choose a valid SE operator (explicit shabaev_local for He)")
    if not np.isfinite(nuclear_mass_me) or nuclear_mass_me <= 0:
        raise ValueError("need positive nuclear mass in electron masses")
    spec = result.calculation_spec
    if (
        spec is None
        or spec.method != "DHF"
        or spec.engine != "bspline"
        or spec.corrections
        or spec.physics["screening_potential"] is not None
        or spec.state["subshells"] != ((1, -1, 2),)
    ):
        raise ValueError("require bare 1s² DHF reference")
    ws = result._bsp_data
    n = radial
    orders = 2 * lmax + 1
    dim = max((3 * lmax - 1) * n * n, orders * n * (n + 1) // 2)
    width = ws["ns"] * ws["ksp"]
    estimate = 8 * (5 * dim**2 + 3 * width**2 + 2 * (orders**2 + 8) * width * n * n)
    if not estimate <= max_bytes:
        raise MemoryError("pair block budget exceeded")
    f = pair.gw.reference(result, lmax=lmax)
    try:
        grid = f.cache.bsp_data["gr"]
        potential = pair.gw.projected_poles.SampledNuclearPotential(
            grid,
            np.array([result._nuclear_potential(r) for r in grid.flat]).reshape(
                grid.shape
            ),
        )
        spin = {}
        h = {}
        for k in dict.fromkeys(t[1] for t in f.keys):
            spin[k], h[k] = pair._contract(f, potential, k, n)
        channels, ham = zip(
            *(_electric(f, spin, h, j, tile) for j in (0, 1)), strict=True
        )
        primary = np.concatenate(
            [np.repeat((np.arange(n) == 0) & (a == -1), n) for a, _ in channels[1]]
        )
        lower = 2 * min(la.eigvalsh(a)[0] for a in h.values()) - 1.0

        def spectrum():
            return _state(f, spin, channels, ham, lower, primary)

        data = {"dc": spectrum()}
        for j, t in enumerate(ham):
            t += _magnetic(f, spin, channels[j], j, len(t), tile)
        data["breit"] = spectrum()
        nms = {
            k: recoil.recoil_radial_matrix([(p, q, k) for p, q in x], ws, result.Z)
            for k, x in spin.items()
        }
        for j, t in enumerate(ham):
            t += (
                _one_body(nms, channels[j], j, len(t))
                + _sms(f, spin, channels[j], j, len(t))
            ) / nuclear_mass_me
        data["recoil"] = spectrum()
        v = _radiative(f, spin, se_method)
        for j, t in enumerate(ham):
            t += _one_body(v, channels[j], j, len(t))
        data["qed"] = spectrum()
        return f, data
    finally:
        f.cache.release_shared_banks()
