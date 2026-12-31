"""Open, neutral, static-exchange Dirac response to real localized sources.

The resolvent is (H - T - i0)^-1. Return electron removal terms (Ha)
and positive widths 2 Im. A finite-interior negative-branch subtraction
approximates the no-pair projection, to be checked with the surface radius.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from atomx.constants import C_SQ, C
from atomx.methods import mbpt
from atomx.numerics.shooting.dirac_coulomb import dirac_coulomb_outgoing


def coupled_sources(b, c, h, k, direct, exchange, same):
    """Reduced, signed J-channel sources with the same average as hole_self_energy."""
    tb, tc, th, tr = map(mbpt.twoj_of_kappa, (b, c, h, k))
    if same and b != c:
        raise ValueError("equivalent holes must have equal kappa")
    if not direct and not exchange:
        raise ValueError("missing radial sources")
    source = next(iter(direct.values() if direct else exchange.values()))
    xd = {
        j: v * mbpt.reduced_C_jj(b, h, j) * mbpt.reduced_C_jj(c, k, j)
        for j, v in direct.items()
    }
    xe = {
        j: v * mbpt.reduced_C_jj(b, k, j) * mbpt.reduced_C_jj(c, h, j)
        for j, v in exchange.items()
    }
    out = []
    for j in range(max(abs(tb - tc), abs(th - tr)), min(tb + tc, th + tr) + 1, 2):
        # Equal n,kappa: the two identical half-integer j holes admit
        # only even J. Apply this before subtracting rounded amplitudes.
        if same and j % 4:
            continue
        a = mbpt._recouple_table(tb, tc, th, tr, j, xd)
        x = mbpt._recouple_table(tb, tc, tr, th, j, xe)
        out.append(
            np.sqrt((j + 1) / ((th + 1) * (1 + same)))
            * (a - (-1) ** ((th + tr - j) // 2) * x)
        )
    return np.column_stack(out) if out else np.zeros((len(source), 0))


@dataclass(frozen=True)
class OpenBlock:
    """Spectral decomposition on the same-kappa occupied complement."""

    kappa: int
    radius: float
    energies: np.ndarray
    vectors: np.ndarray
    surface: np.ndarray
    overlap: float
    gram: float
    backward_error: float

    def evaluate(self, threshold, sources):
        """Sum diagonal responses of independent, real, dual-space columns.

        Isolate the nearest pole analytically before the rank-one update.
        No photon scale, empirical width or level-spacing estimate enters.
        """
        if (
            not np.isfinite(threshold)
            or threshold <= 0
            or sources.ndim != 2
            or sources.shape[0] != len(self.vectors)
            or not sources.shape[1]
            or not np.isrealobj(sources)
            or not np.isfinite(sources).all()
        ):
            raise ValueError("invalid threshold or source")
        amps = self.vectors.T @ sources
        p, q = dirac_coulomb_outgoing(threshold, self.kappa, 0, self.radius)
        flux = C * q / p - self.kappa / (2 * self.radius)
        gap = self.energies - threshold
        m = np.argmin(abs(gap))
        g = gap[m]
        gap[m] = np.inf
        if np.any(gap == 0):
            raise ArithmeticError("multiple coincident box roots")
        inv = 1 / gap
        t = self.surface
        a = amps[m]
        b = (inv * t) @ amps
        z = 1 - flux * ((inv * t) @ t)
        den = g * z - flux * t[m] ** 2
        if not abs(den) > 0:
            raise ArithmeticError("closed surface pole")
        sq = np.einsum("ij,ij->i", amps, amps)
        response = (
            inv @ sq + (z * (a @ a) + flux * (2 * t[m] * (b @ a) + g * (b @ b))) / den
        )
        # The nearest root at T>0 belongs to the positive branch.
        negative = self.energies < -1.5 * C_SQ
        if negative[m]:
            raise ArithmeticError("no physical branch near the threshold")
        sea = inv[negative] @ sq[negative]
        width = 2 * flux.imag * np.sum(abs((g * b + t[m] * a) / den) ** 2)
        if not (
            width >= 0
            and abs(2 * response.imag - width) < 1e-9 * max(1, width)
            and np.isfinite([width, response.real, sea]).all()
        ):
            raise ArithmeticError("violated surface flux identity")
        return float(response.real - sea), float(width), float(sea)


def projected_block(ws, h, s, kappa, occupied):
    """Factor the inner problem with Bloch surface, both Dirac branches."""
    n, p = ws["ns"], ws["nsp"]
    radius = ws["t"][n]
    if (
        not isinstance(kappa, int)
        or kappa == 0
        or p + 1 != n
        or ws["nsq"] != n
        or not radius > 0
        or ws["tp"][p] != radius
        or h.shape != (2 * n, 2 * n)
        or h.shape != s.shape
        or occupied.ndim != 2
        or occupied.shape[0] != 2 * n
        or occupied.shape[1] >= 2 * n - 3
        or np.any(occupied[[0, p, n]])
        or any(
            not np.isrealobj(x) or not np.isfinite(x).all() for x in (h, s, occupied)
        )
    ):
        raise ValueError("expected real, kinetic-balance surface data")
    keep = np.r_[1:p, n + 1 : 2 * n]
    h = h[np.ix_(keep, keep)]
    s = s[np.ix_(keep, keep)]
    if np.max(abs(h - h.T)) > 1e-9 or np.max(abs(s - s.T)) > 1e-12:
        raise ValueError("non-Hermitian inner problem")
    constraints = s @ occupied[keep]
    if occupied.shape[1]:
        q, r = linalg.qr(constraints, mode="full")
        if np.min(abs(np.diag(r))) < 1e-12:
            raise ValueError("dependent occupied orbitals")
        u = q[:, occupied.shape[1] :]
        h, s = u.T @ h @ u, u.T @ s @ u
    else:
        u = None
    e, v = linalg.eigh(h, s)
    sv = s @ v
    gram = float(np.max(abs(v.T @ sv - np.eye(len(e)))))
    defect = h @ v - sv * e
    err = float(
        np.max(
            linalg.norm(defect, axis=0)
            / (
                (linalg.norm(h, np.inf) + abs(e) * linalg.norm(s, np.inf))
                * linalg.norm(v, axis=0)
            )
        )
    )
    basis = v if u is None else u @ v
    overlap = float(np.max(abs(constraints.T @ basis), initial=0.0))
    if not (err < 1e-9 and gram < 1e-7 and overlap < 1e-8):
        raise ArithmeticError(f"interior residual {err=} {gram=} {overlap=}")
    vectors = np.zeros((2 * n, len(e)))
    vectors[keep] = basis
    return OpenBlock(
        kappa, float(radius), e, vectors, vectors[p - 1], overlap, gram, err
    )


def dispersion(block, ws, h, s, occupied, source, threshold, edges, orders):
    """Subtracted real-axis check using independent energy-normalized spinors.

    Evaluate the regular moments about -1 Ha on the interior no-pair
    spectrum. Integrate the fourth-order remainder by singularity subtraction.
    A possible discrete component is outside that integration.
    """
    from atomx.properties.transitions.auger_exchange import matched_continuum

    orders = tuple(orders)
    edges = np.asarray(edges, float)
    if not (
        edges.ndim == 1
        and edges.size >= 3
        and edges[0] == 0
        and np.all(np.diff(edges) > 0)
        and 0 < threshold < edges[-2]
        and all(type(n) is int and n >= 2 for n in orders)
    ):
        raise ValueError("invalid dispersion mesh")
    grid = [np.array([threshold])]
    jobs = []
    for n in orders:
        x, w = np.polynomial.legendre.leggauss(n)
        size = np.diff(edges)[:, None] / 2
        points = (edges[:-1, None] + size * (1 + x)).ravel()
        if np.any(abs(points - threshold) < 1e-12):
            raise ValueError("coincident singular quadrature node")
        grid.append(points)
        jobs.append((n, points, (size * w).ravel()))
    scattering = matched_continuum(
        ws, h, s, block.kappa, 0, np.concatenate(grid), occupied
    )
    values = np.sum((scattering.coefficients.T @ source) ** 2, axis=1)
    rho = values[0]
    physical = block.energies > -1.5 * C_SQ
    e = block.energies[physical]
    norm = np.sum((block.vectors[:, physical].T @ source) ** 2, axis=1)
    if np.any(abs(e + 1) < 1e-8) or np.any(abs(e) < 1e-10):
        raise ArithmeticError("unresolved subtraction point or threshold")
    ratio = (1 + threshold) / (1 + e)
    moments = np.sum(norm / (1 + e) * (1 + ratio + ratio**2 + ratio**3))
    bound = e < 0
    remainder = np.sum(norm[bound] * ratio[bound] ** 4 / (e[bound] - threshold))
    out = {}
    offset = 1
    for n, points, w in jobs:
        spectrum = values[offset : offset + len(w)]
        offset += len(w)
        integrand = (spectrum * ((1 + threshold) / (1 + points)) ** 4 - rho) / (
            points - threshold
        )
        for stop in edges[-2:]:
            mask = points < stop
            integ = w[mask] @ integrand[mask] + rho * np.log(
                (stop - threshold) / threshold
            )
            out[f"{n}/{stop:g}"] = float(moments + remainder + integ)
    cutoff = edges[-1]
    return dict(
        pv_Ha=out,
        width_Ha=float(2 * np.pi * rho),
        regular_Ha=float(moments),
        bound_remainder_Ha=float(remainder),
        tail_bound_Ha=float(
            norm.sum() * ((1 + threshold) / (1 + cutoff)) ** 4 / (cutoff - threshold)
        ),
        matching=scattering.max_matching_error,
        overlap=scattering.max_overlap,
        residual=scattering.max_residual,
    )
