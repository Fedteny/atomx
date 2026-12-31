"""Multipole-resolved, no-pair G0W0 on a spherical closed-shell DHF reference.

The bare Fock operator already contains exact exchange. Only the direct
RPA correlation part of the electronic screened Coulomb interaction enters
Sigma here. All energies are Hartree. Real radial amplitudes in the jj
basis include both large and small components. No scalar spin prefactor.
"""

from copy import copy
from dataclasses import dataclass

import numba as nb
import numpy as np
import scipy.linalg as la

from atomx.angular.coefficients import reduced_C_jj
from atomx.methods import compact_poles, projected_poles, rpa
from atomx.numerics.bspline import convol


@dataclass(frozen=True)
class Modes:
    """Direct RPA eigenfrequencies and bare-field factors for one rank."""

    omega: np.ndarray
    transition: np.ndarray
    defect: float

    def response(self, z):
        """Interacting density response in the particle-hole basis."""
        z = complex(z)
        if z.imag < 0 or not np.isfinite(z):
            raise ValueError("retarded frequency required")
        if np.any(z * z == self.omega**2):
            raise ValueError("frequency on an RPA pole")
        return (
            self.transition * (2 * self.omega / (z * z - self.omega**2))
        ) @ self.transition.T


def _svd(f):
    """Column-scaled Jacobi SVD, retaining small singular values and vectors."""
    omega, u, v, scale, _, info = la.lapack.dgejsv(f, joba=0, jobp=0)
    if info or scale[0] != scale[1] or not (omega > 0).all():
        raise ArithmeticError("singular or unconverged response factor")
    return omega[::-1], u[:, ::-1], v[:, ::-1]


def modes(gap, v):
    """Solve sqrt(D)(D+2V)sqrt(D), with D positive and V the ph Hartree kernel."""
    gap = np.asarray(gap)
    v = np.asarray(v)
    if (
        gap.ndim != 1
        or not gap.size
        or np.iscomplexobj(gap)
        or np.iscomplexobj(v)
        or v.shape != (gap.size, gap.size)
        or not np.isfinite(gap).all()
        or not np.isfinite(v).all()
        or not (gap > 0).all()
        or not np.allclose(v, v.T, atol=1e-10, rtol=1e-12)
    ):
        raise ValueError("expected positive gaps and a real symmetric ph interaction")
    root = np.sqrt(gap)
    h = (v + v.T + np.diag(gap)) * np.outer(root, root)
    # Diagonal scaling of Casida's matrix can span many orders of
    # magnitude for uncut Dirac box states. An SVD of its Cholesky
    # factor resolves small singular values without squaring the range.
    f = np.linalg.cholesky(h)
    omega, _, u = _svd(f.T)
    t = u * root[:, None] / np.sqrt(omega)
    dual = u * np.sqrt(omega) / root[:, None]
    defect = max(
        np.max(abs(t.T @ dual - np.eye(len(gap)))),
        np.max(
            abs((gap[:, None] * t + 2 * v @ t - dual * omega) / np.maximum(1, omega))
        ),
    )
    if not defect < 1e-7:
        raise ArithmeticError(f"RPA equations not satisfied {defect}")
    return Modes(omega, t, float(defect))


@dataclass(frozen=True)
class PoleSum:
    """Spectral representation of one diagonal retarded correlation self-energy."""

    poles: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        if (
            self.weights.shape != self.poles.shape
            or self.poles.ndim != 1
            or (
                np.iscomplexobj(self.poles)
                or np.iscomplexobj(self.weights)
                or not np.isfinite(self.poles).all()
                or not np.isfinite(self.weights).all()
                or (self.weights < 0).any()
            )
        ):
            raise ValueError("real poles and nonnegative spectral weights required")

    def at(self, z):
        """Return Sigma_c(z) and its analytic energy derivative."""
        z = complex(z)
        if z.imag < 0 or not np.isfinite(z):
            raise ValueError("retarded frequency required")
        active = self.weights > 0
        delta = z - self.poles[active]
        if (delta == 0).any():
            raise ValueError("frequency on a self-energy pole")
        terms = self.weights[active] / delta
        return terms.sum(), -(terms / delta).sum()


@nb.njit(cache=True)
def _density(spinors, pairs, order):
    """Symmetric band of P_i P_j + Q_i Q_j for each ordered radial pair."""
    ns = spinors.shape[-1]
    rho = np.zeros((len(pairs), ns, order))
    for row, (a, b) in enumerate(pairs):
        for k in range(2):
            convol._accumulate_density_sym(
                rho[row], spinors[a, k], spinors[b, k], ns, order, 1.0
            )
    return rho.reshape((len(pairs), ns * order))


@nb.njit(cache=True)
def _fields(rho, factors):
    ns, order = factors[1].shape[::-1]
    v = np.empty_like(rho)
    for j in range(len(v)):
        v[j] = convol._convol_case1_semiseparable_t(
            *factors, rho[j].reshape((ns, order)), ns, order, order
        ).ravel()
    return v


@dataclass(frozen=True)
class Reference:
    """DHF orbitals, positive complement and its private quadrature cache."""

    keys: tuple
    nocc: int
    spinors: np.ndarray
    energies: np.ndarray
    cache: projected_poles.ProjectionCache
    gram: float
    nuclear_charge: int
    lmax: int
    roots: int | None

    @property
    def occupied(self):
        return self.keys[: self.nocc]

    @property
    def virtuals(self):
        return self.keys[self.nocc :]

    def density(self, pairs):
        ij = np.asarray(pairs)
        if (
            ij.ndim != 2
            or ij.shape[1] != 2
            or ij.dtype.kind not in "iu"
            or np.any(ij < 0)
            or np.any(ij >= len(self.keys))
        ):
            raise ValueError("invalid radial pair indices")
        return _density(
            self.spinors, ij.astype(np.int64, copy=False), self.cache.bsp_data["ksp"]
        )


def reference(result, *, lmax, roots=None):
    """Closed parent and positive-energy eigenvectors, ordered within each kappa.

    roots=None retains every virtual eigenvector. If specified it must
    be available in each block. Negative first tuple entries are local
    box-root labels, never physical principal quantum numbers.
    """
    if roots is not None and (type(roots) is not int or roots < 1):
        raise ValueError("positive root count required")
    cache = projected_poles.ProjectionCache(result._bsp_data)
    if not result.converged or result._nuclear_potential is None:
        raise ValueError("converged DHF and nuclear potential required")
    grid = cache.bsp_data["gr"]
    values = np.array([result._nuclear_potential(x) for x in grid.flat]).reshape(
        grid.shape
    )
    if not np.isfinite(values).all():
        raise ValueError("nonfinite nuclear potential")
    trial = copy(result)
    trial._nuclear_potential = projected_poles.SampledNuclearPotential(grid, values)
    shells, stacks, gram = compact_poles.virtual_basis(trial, lmax, cache)
    keys = [(s.n, s.kappa) for s in result.subshells]
    spinors = [(v.p, v.q) for v in shells.values()]
    energy = [v.e for v in shells.values()]
    for k, (p, q, e) in stacks.items():
        if (roots is not None and len(e) < roots) or (np.diff(e) < 0).any():
            raise ValueError("unavailable or unordered positive roots")
        for j, value in enumerate(e[:roots]):
            keys.append((-j - 1, k))
            spinors.append((p[:, j], q[:, j]))
            energy.append(value)
    if len(set(keys)) != len(keys) or len(shells) != len(result.subshells):
        raise ValueError("duplicate spinors")
    return Reference(
        tuple(keys),
        len(shells),
        np.array(spinors),
        np.array(energy),
        cache,
        gram,
        result.Z,
        lmax,
        roots,
    )


def _mode_fields(ref, k):
    pairs = rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2 * k, (-1) ** k)
    if not pairs:
        return None
    index = {key: i for i, key in enumerate(ref.keys)}
    rows = [(index[p], index[h]) for p, h in pairs]
    delta = np.array([ref.energies[p] - ref.energies[h] for p, h in rows])
    a = np.array([reduced_C_jj(p[1], h[1], k) for p, h in pairs]) / np.sqrt(2 * k + 1)
    densities = ref.density(rows) * a[:, None]
    fields = _fields(densities, ref.cache.get_coulomb_factors(k))
    v = densities @ fields.T
    sol = modes(delta, v)
    # T T^T / Omega = (D + 2 V)^-1, independently checked in the
    # potential acting on the original transition charges.
    residues = sol.transition.T @ fields
    response = sol.response(0).real
    error = np.max(abs((np.diag(delta) + 2 * v) @ response + 2 * np.eye(len(v))))
    if not error < 1e-7:
        raise ArithmeticError(f"static Dyson check failed {error}")
    return rows, sol, residues, float(error)


@dataclass
class Screening:
    """QP corrections and radial correlation integrals for the BSE."""

    reference: Reference
    active: tuple
    sigma: np.ndarray
    residue: np.ndarray
    poles: dict
    blocks: dict
    checks: dict

    @property
    def shift(self):
        return self.residue * self.sigma


@nb.njit(cache=True)
def _action(fields, orb):
    """Apply the real symmetric screened band to both spinor components."""
    nm, ns, order = fields.shape
    out = np.zeros((nm, 2, ns))
    for j in range(nm):
        for i in range(ns):
            for a in range(2):
                out[j, a, i] += fields[j, i, 0] * orb[a, i]
            for s in range(1, min(order, ns - i)):
                f = fields[j, i, s]
                for a in range(2):
                    out[j, a, i] += f * orb[a, i + s]
                    out[j, a, i + s] += f * orb[a, i]
    return out.reshape((nm, 2 * ns))


def _vertices(ref, i, ms, fields):
    # Contract the spline band first, reducing the final GEMM width
    # from ns*order to 2*ns. No energy selection of intermediate states.
    ns = ref.spinors.shape[-1]
    action = _action(fields.reshape(len(fields), ns, -1), ref.spinors[i])
    return ref.spinors[ms].reshape(len(ms), -1) @ action.T


@nb.njit(cache=True)
def _on_shell(radial, angular, levels, energy, nocc, omega):
    value = 0.0
    slope = 0.0
    for j in range(len(levels)):
        for t in range(len(omega)):
            w = radial[j, t] ** 2 * angular[j]
            pole = levels[j] + (-omega[t] if j < nocc else omega[t])
            if w > 0:
                delta = energy - pole
                if not delta:
                    raise ArithmeticError("singular on-shell self-energy")
                value += w / delta
                slope -= w / delta / delta
    return value, slope


def screen(ref, active, *, save_poles=()):
    """Static W_c and diagonal, linearized G0W0; internal sums use all of ref.

    active gives external spinor indices only. Each retained rank is
    streamed in radial pair tiles. Store full causal pole expansions only
    for explicitly requested external states, including every nonzero mode.
    """
    active = tuple(active)
    save_poles = tuple(save_poles)
    if (
        not active
        or any(type(i) is not int for i in (*active, *save_poles))
        or len(set(active)) != len(active)
        or not set(active) <= set(range(len(ref.keys)))
        or not set(save_poles) <= set(active)
    ):
        raise ValueError("invalid external state list")
    rows = {i: [] for i in save_poles}
    sig = np.zeros(len(active))
    slope = np.zeros_like(sig)
    orders = [int(x[1]) for x in ref.keys]
    blocks = {}
    checks = {}
    for k in range(max(map(abs, orders[: ref.nocc])) + max(map(abs, orders))):
        data = _mode_fields(ref, k)
        if data is None:
            continue
        pairs, mode, fields, err = data
        checks[k] = (len(pairs), float(mode.omega[0]), mode.defect, err)
        # Only pair types ph|ph and pp|hh are needed in A and B.
        occupied = [i for i in active if i < ref.nocc]
        hh = [
            (i, j)
            for i in occupied
            for j in occupied
            if reduced_C_jj(orders[i], orders[j], k)
        ]
        ph = ref.density(pairs) @ fields.T
        wph = (-2 * ph / mode.omega) @ ph.T
        lookup = {pair: j for j, pair in enumerate(pairs)}
        vh = None if not hh else (-2 * ref.density(hh) @ fields.T / mode.omega).T
        pp = {}
        channels = {}
        for row, i in enumerate(active):
            order = orders[i]
            if order not in channels:
                angular = np.array([reduced_C_jj(order, m, k) for m in orders]) ** 2 / (
                    2 * abs(order)
                )
                ms = np.flatnonzero(angular)
                channels[order] = (
                    ms,
                    angular[ms],
                    ref.energies[ms],
                    int((ms < ref.nocc).sum()),
                )
            ms, angular, levels, no = channels[order]
            if not len(ms):
                continue
            radial = _vertices(ref, i, ms, fields)
            value, derivative = _on_shell(
                radial, angular, levels, ref.energies[i], no, mode.omega
            )
            sig[row] += value
            slope[row] += derivative
            if i in rows:
                energies = levels[:, None] + np.where(
                    ms[:, None] < ref.nocc, -mode.omega, mode.omega
                )
                weights = radial**2 * angular[:, None]
                rows[i].append((energies.ravel(), weights.ravel()))
            if i >= ref.nocc and hh:
                projections = radial @ vh
                for m, line in zip(ms, projections, strict=True):
                    if m >= ref.nocc:
                        pp[i, m] = line
        blocks[k] = (lookup, wph, {pair: j for j, pair in enumerate(hh)}, pp)
    if not np.isfinite([sig, slope]).all():
        raise ArithmeticError("invalid quasiparticle correction")
    poles = {
        i: PoleSum(*(np.concatenate(v) for v in zip(*parts, strict=True)))
        for i, parts in rows.items()
        if parts
    }
    if poles.keys() != rows.keys():
        raise ValueError("no transitions for requested spectrum")
    return Screening(ref, active, sig, 1 / (1 - slope), poles, blocks, checks)
