"""Static exchange and projected real Dirac scattering in one angular channel."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from atomx.angular.coefficients import exchange_k_range, exchange_lambda
from atomx.constants import C_SQ, C
from atomx.numerics.bspline.convol import build_slater_rk_bilinear
from atomx.numerics.shooting.dirac_coulomb import dirac_coulomb_outgoing


def exchange_block(ws, cache, kappa, shell, p, q):
    """Positive exchange matrix for ONE electron averaged over a jj subshell.

    For a spherical configuration subtract the occupation times this matrix
    from the direct-field Hamiltonian. Both radial components are required.
    Inputs use the padded kinetic-balance B-spline layout. The cache must
    refer to this same grid. This is a frozen configuration average and
    does not couple different residual ionic terms.
    """
    if not kappa or not shell or not cache.same_grid(ws):
        raise ValueError("expected nonzero kappas and a matching grid")
    n = ws["ns"]
    if (
        p.shape != (n,)
        or q.shape != (n,)
        or np.iscomplexobj(p)
        or np.iscomplexobj(q)
        or not np.isfinite([p, q]).all()
        or np.any(p[ws["nsp"] :])
        or np.any(q[ws["nsq"] :])
    ):
        raise ValueError("expected finite real padded orbitals")
    out = np.zeros((2 * n, 2 * n))
    for rank in exchange_k_range(kappa, shell):
        coeff = exchange_lambda(kappa, shell, rank) / (4 * abs(kappa * shell))
        pp, qq, pq, qp = build_slater_rk_bilinear(
            p, q, p, q, ws, rank, cache=cache, factored=True
        )
        out[:n, :n] += coeff * pp
        out[n:, n:] += coeff * qq
        out[:n, n:] += coeff * pq
        out[n:, :n] += coeff * qp
    return out


@dataclass(frozen=True)
class ScatteringBlock:
    """Columns of delta-energy normalized inner spinors, phase modulo pi."""

    coefficients: np.ndarray
    phase: np.ndarray
    max_residual: float
    max_overlap: float
    max_matching_error: float


def matched_continuum(ws, h, s, kappa, charge, kinetic, occupied):
    """Solve a projected Hermitian B-spline Dirac problem with a Coulomb tail.

    Use atomic units. H includes exactly the surface operator from
    build_dirac_matrices, and the direct and optional nonlocal terms.
    S is the native radial metric. Supply the occupied same-kappa spinors
    as columns in this basis (zero columns switches off projection).
    All exchange sources and occupied constraints must vanish to numerical
    accuracy at the boundary. Outside it, V=-charge/r.

    At energy E, (H-E S) y = c |P_R> [Q(R)-b P(R)] in the S-orthogonal
    complement, b=kappa/(2 c R). One full eigendecomposition represents
    this driven response at every requested energy. Keep both Dirac
    branches in this inner resolvent; all external waves have positive E.
    Use Coulomb matching for the absolute amplitude. Singularities of
    the isolated box are removed by a common rescaling, without widths.
    """
    n = ws["ns"]
    p, q = ws["nsp"], ws["nsq"]
    radius = ws["t"][q]
    energies = np.asarray(kinetic)
    obs = np.asarray(occupied)
    if (
        not kappa
        or int(kappa) != kappa
        or not np.isfinite(charge)
        or p + 1 != q
        or q != n
        or radius <= 0
        or ws["tp"][p] != radius
        or h.shape != (2 * n, 2 * n)
        or h.shape != s.shape
        or obs.ndim != 2
        or obs.shape[0] != 2 * n
        or obs.shape[1] >= 2 * n - 3
        or energies.ndim != 1
        or not energies.size
        or any(
            x.dtype.kind not in "fiu" or not np.isfinite(x).all()
            for x in (h, s, energies, obs)
        )
        or np.min(energies) <= 0
    ):
        raise ValueError(
            "expected positive energies and compatible real kinetic-balance matrices"
        )
    # Remove only the origin and the unused P padding. Retain the outer endpoint.
    keep = np.r_[1:p, n + 1 : n + q]
    boundary = p - 2
    H = h[np.ix_(keep, keep)]
    S = s[np.ix_(keep, keep)]
    if np.max(abs(H - H.T)) > 1e-9 or np.max(abs(S - S.T)) > 1e-12:
        raise ValueError("non-Hermitian interior problem")
    if np.any(obs[[0, p, n]]):
        raise ValueError("occupied spinor has a nonzero origin or padding")
    constraints = S @ obs[keep]
    if obs.shape[1]:
        basis, r = linalg.qr(constraints, mode="full")
        if np.min(abs(np.diag(r))) < 1e-12:
            raise ValueError("dependent occupied orbitals")
        basis = basis[:, obs.shape[1] :]
        vals, waves = linalg.eigh(basis.T @ H @ basis, basis.T @ S @ basis)
        waves = basis @ waves
    else:
        vals, waves = linalg.eigh(H, S)
        basis = None
    gaps = vals[:, None] - energies
    nearest = np.argmin(abs(gaps), axis=0)
    where = (nearest, np.arange(energies.size))
    scale = gaps[where].copy()
    gaps[where] = 1
    if np.any(gaps == 0):
        raise ArithmeticError("multiple box poles at a requested energy")
    weights = scale / gaps
    weights[where] = 1
    y = waves @ (weights * (C * waves[boundary, :, None]))
    # One residual correction in the constrained space. The nearest
    # internal mode sets the arbitrary amplitude. Correct its drive
    # instead of dividing by its (possibly vanishing) eigenvalue gap.
    drive = C * scale
    defect = H @ y - (S @ y) * energies
    defect[boundary] -= drive
    rhs = waves.T @ defect
    surface = waves[boundary, nearest]
    if np.any(surface == 0):
        raise ArithmeticError("uncoupled nearest surface pole")
    adjust = rhs[where] / surface
    rhs = waves[boundary, :, None] * adjust - rhs
    rhs[where] = 0
    y += waves @ (rhs / gaps)
    drive += adjust
    large = y[boundary]
    small = drive / C + kappa / (2 * radius * C) * large
    tail = np.array(
        [dirac_coulomb_outgoing(e, kappa, charge, radius) for e in energies]
    )
    f, g = tail.imag.T, tail.real.T
    det = f[0] * g[1] - f[1] * g[0]
    expected = -np.sqrt(energies / (energies + 2 * C_SQ))
    regular = (large * g[1] - small * g[0]) / det
    irregular = (small * f[0] - large * f[1]) / det
    amp = np.hypot(regular, irregular)
    momentum = np.sqrt(energies * (2 + energies / C_SQ))
    target = np.sqrt((2 + energies / C_SQ) / (np.pi * momentum))
    if not np.all(np.isfinite(amp) & (amp > 0)):
        raise ArithmeticError("singular matching amplitude")
    norm = target / amp
    y *= norm
    phase = np.arctan2(irregular, regular)
    # The weak Bloch flux used to match need not agree with the endpoint
    # of a poorly resolved small-component spline. Check both traces.
    boundary_error = np.hypot(
        y[boundary] - target * (np.cos(phase) * f[0] + np.sin(phase) * g[0]),
        y[-1] - target * (np.cos(phase) * f[1] + np.sin(phase) * g[1]),
    )
    matching = max(np.max(abs(det / expected - 1)), np.max(boundary_error / target))
    # Relative residual of the weak equation, after projection, including
    # both the drive and kinetic term in the normalization.
    drive *= norm
    kinetic_term = (S @ y) * energies
    residual = H @ y - kinetic_term
    residual[boundary] -= drive
    if basis is not None:
        residual = basis.T @ residual
    error = np.max(
        linalg.norm(residual, axis=0) / (linalg.norm(kinetic_term, axis=0) + abs(drive))
    )
    overlap = np.max(abs(constraints.T @ y), initial=0.0)
    if not (error < 1e-6 and matching < 1e-8 and overlap < 1e-8):
        raise ArithmeticError(
            f"continuum residual={error}, matching={matching}, overlap={overlap}"
        )
    coefficients = np.zeros((2 * n, len(energies)))
    coefficients[keep] = y
    return ScatteringBlock(
        coefficients, phase, float(error), float(overlap), float(matching)
    )
