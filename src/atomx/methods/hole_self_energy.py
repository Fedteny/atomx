"""Diagonal Coulomb Σ^(2) at a closed-shell Dirac–Fock removal pole.

These are *electron* self energies (Ha). Photon shifts are Σ_L − Σ_K.
The finite-box principal value is a continuum diagnostic and requires
independent radial, partial-wave and energy-window convergence checks.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

from atomx.methods import mbpt
from atomx.numerics.bspline.convol import ConvolCache
from atomx.types import TheoryLevel


@dataclass(frozen=True)
class Pole:
    """Real self-energy terms and positive full width in atomic units."""

    particle: float
    closed: float
    open_pv: float
    scalar: float
    width: float
    channels: int

    @property
    def beyond_spherical(self):
        """Remove only the second-order average-configuration relaxation."""
        return self.particle + self.closed + self.open_pv - self.scalar


def box_pv(energy, weight, threshold):
    """Estimate PV Σ w/(E−T) and 2πρ(T) on a resolved positive box ladder.

    In level index x the singular part is ρ(T)/(x−t), E(t)=T.
    Subtract its infinite uniform-lattice sum −πρ cot(πt). Treat the
    nearest summand and the cotangent together, including at coincidence.
    Requires a smooth ladder with at least two samples on either side.
    """
    if (
        not np.isrealobj(energy)
        or not np.isrealobj(weight)
        or not np.isrealobj(threshold)
        or np.ndim(threshold) != 0
    ):
        raise ValueError("require a real continuum ladder and threshold")
    e, w = np.asarray(energy, float), np.asarray(weight, float)
    if (
        e.ndim != 1
        or e.shape != w.shape
        or e.size < 5
        or not np.isfinite(e).all()
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or e[0] <= 0
        or np.any(np.diff(e) <= 0)
        or not e[1] < threshold < e[-2]
    ):
        raise ValueError("invalid or unresolved positive-energy continuum ladder")
    x = np.arange(e.size)
    es, ws = CubicSpline(x, e), PchipInterpolator(x, w)
    j = np.searchsorted(e, threshold)
    t = brentq(lambda u: es(u) - threshold, j - 1, j)
    if es(t, 1) <= 0:
        raise ValueError("nonmonotone interpolated continuum")
    rho = float(ws(t) / es(t, 1))
    if not np.isfinite(rho) or rho < 0:
        raise ValueError("invalid interpolated spectral density")
    i = round(t)
    d = t - i
    outside = x != i
    regular = np.sum(w[outside] / (e[outside] - threshold))
    # On the segment containing t write E(t) = E_i + d D, w(t) = w_i + d W.
    # Then (rho - w_i / D) / d = (W - w_i D'/D) / E'(t), finite even
    # at d=0. PCHIP is C1, so take its second derivative on this segment.
    seg = i if d >= 0 else i - 1

    def divided_difference(spline):
        a = spline.c[0, seg]
        b = spline.c[1, seg] + 3 * a * (i - seg)
        return spline(i, 1) + d * (b + a * d), b + 2 * a * d

    slope, slope_prime = divided_difference(es)
    w_slope, _ = divided_difference(ws)
    if not slope > 0:
        raise ValueError("invalid local energy spacing")
    u = np.pi * d
    cot = (
        -np.pi * u * (1 / 3 + u * u / 45 + 2 * u**4 / 945)
        if abs(u) < 1e-2
        else np.pi / np.tan(u) - 1 / d
    )
    near = (w_slope - w[i] * slope_prime / slope) / es(t, 1) + rho * cot
    return float(regular + near), 2 * np.pi * rho


def _weights(b, c, h, r, direct, exchange, same):
    """Sum over magnetic substates, averaging only the external leg."""
    tb, tc, th, tr = map(mbpt.twoj_of_kappa, (b, c, h, r))
    xd = {
        k: val * mbpt.reduced_C_jj(b, h, k) * mbpt.reduced_C_jj(c, r, k)
        for k, val in direct.items()
    }
    xe = {
        k: val * mbpt.reduced_C_jj(b, r, k) * mbpt.reduced_C_jj(c, h, k)
        for k, val in exchange.items()
    }
    w = 0.0
    for j in range(max(abs(tb - tc), abs(th - tr)), min(tb + tc, th + tr) + 1, 2):
        vd = mbpt._recouple_table(tb, tc, th, tr, j, xd)
        ve = mbpt._recouple_table(tb, tc, tr, th, j, xe)
        w += (j + 1) * (vd - (-1) ** ((th + tr - j) // 2) * ve) ** 2
    return w / ((th + 1) * (1 + same))


def _scalar(h, a, direct, exchange, same):
    """Trace of <h a||h r> for κ_r=κ_a. 'same' means identical nκ."""
    gh, ga = 2 * abs(h), 2 * abs(a)
    mean = direct[0] - sum(
        mbpt.exchange_lambda(h, a, k) * v for k, v in exchange.items()
    ) / (gh * ga)
    # Within h the remaining gh−1 electrons each lose gh/(gh−1) times
    # the all-m trace, which includes the vanishing self pair.
    return (gh**2 / (gh - 1) if same else ga) * mean**2


@dataclass(frozen=True)
class _Shell:
    p: np.ndarray
    q: np.ndarray
    k: int
    e: float


def _tables(h, shells, stacks, ws, cache):
    # R^k(h b, a r) for every occupied b and every virtual r. Exchanging
    # electron coordinates avoids building a separate exchange kernel.
    op = np.column_stack([a.p for a in shells])
    oq = np.column_stack([a.q for a in shells])
    vp, vq = (np.column_stack([v[i] for v in stacks.values()]) for i in (0, 1))
    tables = {}
    for i, a in enumerate(shells):
        for k in {k for b in shells for k in mbpt._allowed_k_range(h.k, b.k)}:
            mat = mbpt.build_slater_rk_bilinear(
                h.p, h.q, a.p, a.q, ws, k, cache=cache, factored=True
            )
            tables[i, k] = mbpt.compute_slater_rk_table(mat, op, oq, vp, vq)
    return tables


def _pole(ih, shells, stacks, ws, cache, continuum):
    h = shells[ih]
    # Even for a=h the external leg is distinguished. The ket remains
    # unordered, including the 1/2 for repeated radial states.
    particle = sum(
        mbpt._mbpt2_pair_contribution(
            h.p,
            h.q,
            h.e,
            h.k,
            a.p,
            a.q,
            a.e,
            a.k,
            stacks,
            list(stacks),
            ws,
            cache,
            multipole_max=None,
            same_ab=False,
        )
        for a in shells
    ) / (2 * abs(h.k))
    tables = _tables(h, shells, stacks, ws, cache)
    closed = opened = scalar = width = 0.0
    channels = start = 0
    for r, (_, _, e) in stacks.items():
        col = slice(start, start + len(e))
        start += len(e)
        for ib, ic in combinations_with_replacement(range(len(shells)), 2):
            b, c = shells[ib], shells[ic]
            direct = {
                k: tables[ic, k][ib, col]
                for k in mbpt._allowed_k_range(b.k, h.k)
                if k in mbpt._allowed_k_range(c.k, r)
            }
            exchange = {
                k: tables[ib, k][ic, col]
                for k in mbpt._allowed_k_range(c.k, h.k)
                if k in mbpt._allowed_k_range(b.k, r)
            }
            if not direct and not exchange:
                continue
            w = _weights(b.k, c.k, h.k, r, direct, exchange, ib == ic)
            if not np.any(w):
                continue
            threshold = b.e + c.e - h.e
            pos = e > 0
            if threshold > 0 and continuum:
                pv, gamma = box_pv(e[pos], w[pos], threshold)
                opened += pv
                width += gamma
                channels += 1
                use = ~pos
            else:
                use = np.ones(len(e), dtype=bool)
            delta = e[use] - threshold
            if np.any(abs(delta) < 1e-10):
                raise ValueError("unresolved discrete resonance")
            part = np.sum(w[use] / delta)
            if threshold > 0:
                opened += part
            else:
                closed += part
            if (ih == ib and c.k == r) or (ih == ic and b.k == r):
                d, x = (direct, exchange) if ih == ib else (exchange, direct)
                trace = _scalar(h.k, r, d, x, ib == ic)
                if np.any(trace > w + 1e-12):
                    raise ValueError("scalar projection exceeds full strength")
                scalar += np.sum(trace / delta)
    if not np.isfinite([particle, closed, opened, scalar, width]).all():
        raise ValueError("nonfinite removal pole")
    return Pole(
        float(particle),
        float(closed),
        float(opened),
        float(scalar),
        float(width),
        channels,
    )


def removal_poles(result, labels, *, lmax, ceiling, continuum=True):
    """Compute several hole poles on one projected V^N virtual basis.

    Use a converged bare closed-shell Dirac–Coulomb reference. Return
    (poles by occupied label, counts by κ, maximum Gram error). Turning
    continuum off gives the real discrete sum for finite-space regression
    only. In that mode zero width means the imaginary part was not computed.
    """
    labels = tuple(labels)
    if (
        not result.converged
        or not labels
        or len(set(labels)) != len(labels)
        or not isinstance(lmax, int)
        or lmax < 0
        or not np.isfinite(ceiling)
        or ceiling <= 0
    ):
        raise ValueError("require converged reference, unique labels and valid cutoffs")
    if (
        result.theory_level != TheoryLevel.DIRAC_HARTREE_FOCK
        or getattr(result, "_nuclear_potential", None) is None
    ):
        raise ValueError("require bare Dirac–Coulomb reference with nuclear potential")
    ws = result._bsp_data
    cache = ConvolCache(ws)
    raw = result.orbitals_by_subshell()
    shells = {}
    for s in result.subshells:
        p, q, n = raw[s.n, s.kappa]
        e = result.orbital_energies[s.label]
        if n != 2 * abs(s.kappa) or s.occupation != n or not np.isfinite(e) or e >= 0:
            raise ValueError("require bound closed-shell reference")
        shells[s.label] = _Shell(p, q, s.kappa, e)
    if not set(labels) <= shells.keys():
        raise ValueError("unoccupied external label")
    kappas = [-1] + [k for l in range(1, lmax + 1) for k in (l, -l - 1)]
    fields = mbpt._build_closed_shell_focks(
        result, kappas, cache=cache, potential_mode="VN", factored_exchange=True
    )
    stacks = {}
    gram = 0.0
    for k in kappas:
        H, S = fields.pop(k)
        occ, states = mbpt._virtual_basis_from_fock(result, k, H, S, ceiling, True)
        if not states:
            raise ValueError("empty virtual block")
        vec = np.column_stack([np.r_[p, q] for p, q, _ in occ + states])
        err = np.max(abs(vec.T @ S @ vec - np.eye(vec.shape[1])))
        if not err < 1e-7:
            raise ValueError(f"invalid occupied/virtual metric {err}")
        gram = max(gram, float(err))
        p, q, eps = zip(*states, strict=True)
        if min(eps) - max(a.e for a in shells.values()) <= 1e-10:
            raise ValueError("reference has no occupied-virtual gap")
        stacks[k] = np.column_stack(p), np.column_stack(q), np.array(eps)
    poles = {
        label: _pole(
            list(shells).index(label),
            list(shells.values()),
            stacks,
            ws,
            cache,
            continuum,
        )
        for label in labels
    }
    return poles, {k: len(v[2]) for k, v in stacks.items()}, gram
