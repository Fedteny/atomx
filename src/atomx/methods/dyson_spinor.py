"""Frequency-dependent no-pair Dyson and neutral particle–hole resolvents.

Real radial Dirac spinors, Hartree units. A signed residue is shared
between the two vertices of each RPA mode. No dielectric fit, truncation
of small amplitudes, numerical differentiation, or broadening is used.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

from atomx.angular.coefficients import reduced_C_jj
from atomx.methods import rpa
from atomx.methods import spinor_gw as gw


@dataclass(frozen=True)
class Block:
    """Real signed columns V and a diagonal auxiliary Hamiltonian D."""

    poles: np.ndarray
    v: np.ndarray

    def __post_init__(self):
        if (
            self.poles.ndim != 1
            or self.v.ndim != 2
            or not self.poles.size
            or self.v.shape[1] != self.poles.size
            or self.v.shape[0] < 1
            or any(
                np.iscomplexobj(x) or not np.isfinite(x).all()
                for x in (self.poles, self.v)
            )
        ):
            raise ValueError("invalid auxiliary block")

    def fold(self, z):
        delta = z - self.poles
        if np.any(delta == 0):
            raise ValueError("on an auxiliary pole")
        return (self.v / delta) @ self.v.T

    def lift(self, z, x):
        return (self.v.T @ x) / (z - self.poles)


def _real_frequency(z):
    if not np.isreal(z) or not np.isfinite(z):
        raise ValueError("real frequency required")
    return float(np.real(z))


def _retarded(z):
    z = complex(z)
    if z.imag < 0 or not np.isfinite(z):
        raise ValueError("retarded frequency required")
    return z if z.imag else z.real


def _angular(ref, order, k):
    return np.array([reduced_C_jj(order, m, k) for _, m in ref.keys]) / np.sqrt(
        2 * abs(order)
    )


def _couplings(ref, indices, ms, fields, angular):
    out = np.empty((len(indices), len(ms), len(fields)))
    for j, i in enumerate(indices):
        out[j] = gw._vertices(ref, i, ms, fields)
    out *= angular[ms, None]
    return out


def _modes(ref):
    orders = [key[1] for key in ref.keys]
    for k in range(max(map(abs, orders[: ref.nocc])) + max(map(abs, orders))):
        data = gw._mode_fields(ref, k)
        if data is not None:
            _, mode, fields, _ = data
            yield k, mode.omega, fields


def _eigenpair(h, ordinal):
    """Congruence preserves inertia and resolves zeros in a stiff Dirac box."""
    scale = 1 / np.sqrt(np.maximum(1, abs(h.diagonal())))
    w, u = la.eigh(
        h * np.outer(scale, scale), subset_by_index=[ordinal] * 2, driver="evr"
    )
    v = scale * u[:, 0]
    return w[0] / (v @ v), v / la.norm(v)


@dataclass(frozen=True)
class Pole:
    energy: float
    amplitude: np.ndarray
    residual: float

    @property
    def weight(self):
        return float(self.amplitude @ self.amplitude)


@dataclass(frozen=True)
class Dyson:
    """Full same-kappa matrix in a specified occupied/positive spinor basis."""

    reference: gw.Reference
    indices: tuple
    blocks: tuple

    def inverse(self, z):
        z = _retarded(z)
        h = np.diag(z - self.reference.energies[list(self.indices)])
        for t in self.blocks:
            h -= t.fold(z)
        return h

    def green(self, z):
        """Retarded resolvent. The matrix spectral density is -Im G/pi."""
        return la.inv(self.inverse(z))

    def charge(self, z1, z2):
        """Uniform-density vertex. Includes the equal-frequency limit."""
        z1, z2 = _retarded(z1), _retarded(z2)
        a = np.eye(len(self.indices), dtype=np.result_type(z1, z2, float))
        for t in self.blocks:
            d = (z1 - t.poles) * (z2 - t.poles)
            if (d == 0).any():
                raise ValueError("on an auxiliary pole")
            a += (t.v / d) @ t.v.T
        return a

    def root(self, ordinal, interval):
        """One pole indexed by inertia in an auxiliary-pole-free interval."""
        left, right = map(_real_frequency, interval)
        if (
            type(ordinal) is not int
            or not 0 <= ordinal < len(self.indices)
            or not left < right
        ):
            raise ValueError("invalid ordinal or interval")
        if any(((left <= t.poles) & (t.poles <= right)).any() for t in self.blocks):
            raise ValueError("interval contains auxiliary poles")
        if (
            not _eigenpair(-self.inverse(left), ordinal)[0]
            > 0
            > _eigenpair(-self.inverse(right), ordinal)[0]
        ):
            raise ValueError("interval does not bracket requested pole")
        z = (left + right) / 2
        for _ in range(48):
            h = -self.inverse(z)
            w, u = _eigenpair(h, ordinal)
            norm = 1 + sum(la.norm(t.lift(z, u)) ** 2 for t in self.blocks)
            res = la.norm(h @ u)
            if res < 1e-10 * max(1, abs(z)):
                return Pole(z, u / np.sqrt(norm), float(res))
            if w > 0:
                left = z
            else:
                right = z
            trial = z + w / norm
            z = trial if left < trial < right else (left + right) / 2
        raise ArithmeticError("Dyson root did not converge")


def dyson(ref, kappa):
    """Build all poles for one kappa, including both time orderings of GW."""
    indices = tuple(i for i, (_, k) in enumerate(ref.keys) if k == kappa)
    if type(kappa) is not int or not indices:
        raise ValueError("unknown kappa")
    terms = []
    for k, omega, fields in _modes(ref):
        angular = _angular(ref, kappa, k)
        ms = np.flatnonzero(angular)
        if not len(ms):
            continue
        v = _couplings(ref, indices, ms, fields, angular)
        poles = ref.energies[ms, None] + np.where(ms[:, None] < ref.nocc, -omega, omega)
        terms.append(Block(poles.ravel(), v.reshape(len(indices), -1)))
    return Dyson(ref, indices, tuple(terms))


@dataclass(frozen=True)
class Lines:
    """Residues of selected positive-frequency neutral poles, including dK/dz."""

    omega: np.ndarray
    strength: np.ndarray
    x: np.ndarray
    y: np.ndarray
    auxiliary_norm: np.ndarray
    residual: np.ndarray


@dataclass(frozen=True)
class Response:
    """Particle–hole modes coupled to a positive auxiliary space.

    A and B are the instantaneous blocks. Each auxiliary couples only to
    the same time ordering of the primary sector. Poles must lie above
    the requested positive roots. The dipole acts in the primary sector.
    """

    a: np.ndarray
    b: np.ndarray
    dipole: np.ndarray
    sectors: tuple

    def __post_init__(self):
        n = self.dipole.size
        if (
            not n
            or self.dipole.shape != (n,)
            or np.iscomplexobj(self.dipole)
            or not np.isfinite(self.dipole).all()
            or any(
                x.shape != (n, n)
                or np.iscomplexobj(x)
                or not np.isfinite(x).all()
                or not np.allclose(x, x.T, rtol=1e-12, atol=1e-10)
                for x in (self.a, self.b)
            )
        ):
            raise ValueError("invalid real symmetric response")
        for indices, block in self.sectors:
            if (
                any(not np.issubdtype(type(i), np.integer) for i in indices)
                or len(set(indices)) != len(indices)
                or len(indices) != len(block.v)
                or not set(indices) <= set(range(n))
                or not (block.poles > 0).all()
            ):
                raise ValueError("invalid neutral sector")
        h = self._fold(0.0)
        for sign in (-1, 1):
            la.cholesky(h + sign * self.b)

    def _fold(self, z):
        h = self.a - np.eye(len(self.a)) * z
        for indices, t in self.sectors:
            h[np.ix_(indices, indices)] += t.fold(z)
        return h

    def alpha(self, z):
        z = _retarded(z)
        mat = np.block([[self._fold(z), self.b], [self.b, self._fold(-z)]])
        d = np.tile(self.dipole, 2)
        return d @ la.solve(mat, d, assume_a="sym") / 3

    @property
    def fsum(self):
        """Complete first moment, including all satellites and box states."""
        return (2 / 3) * self.dipole @ (self.a - self.b) @ self.dipole

    def _norm(self, z, x):
        return sum(la.norm(t.lift(z, x[list(idx)])) ** 2 for idx, t in self.sectors)

    def _root(self, ordinal, guess):
        floor = 0.0
        ceiling = min((t.poles.min() for _, t in self.sectors), default=np.inf)
        # The static estimate can be above the first pole even when
        # level repulsion produces a well separated subthreshold root.
        z = guess if 0 < guess < ceiling else ceiling / 2
        for _ in range(56):
            if not floor < z < ceiling:
                raise ValueError("no resolved subthreshold mode")
            pos, neg = self._fold(z), self._fold(-z)
            back = -la.solve(neg, self.b, assume_a="pos")
            w, x = _eigenpair(pos + self.b @ back, ordinal)
            y = back @ x
            satellite = self._norm(z, x) - self._norm(-z, y)
            norm = x @ x - y @ y + satellite
            if not norm > 0:
                raise ArithmeticError("negative excitation norm")
            res = max(la.norm(pos @ x + self.b @ y), la.norm(neg @ y + self.b @ x))
            if res < 1e-10 * max(1, z):
                return z, x / np.sqrt(norm), y / np.sqrt(norm), satellite / norm, res
            if w > 0:
                floor = z
            else:
                ceiling = z
            trial = z + w / norm
            z = trial if floor < trial < ceiling else (floor + ceiling) / 2
        raise ArithmeticError("subthreshold response did not converge")

    def lowest(self, count):
        """Return ordered roots below the first auxiliary threshold only."""
        from atomx.methods.spinor_bse import solve

        if type(count) is not int or not 1 <= count <= len(self.a):
            raise ValueError("invalid root count")
        seed = solve(self._fold(0.0), self.b, self.dipole)
        roots = [self._root(i, s) for i, s in enumerate(seed.omega[:count])]
        w, x, y, q, err = (np.stack(t, axis=-1) for t in zip(*roots, strict=True))
        if (np.diff(w) <= 1e-10).any():
            raise ArithmeticError("unresolved or degenerate roots")
        return Lines(w, (2 / 3) * w * (self.dipole @ (x + y)) ** 2, x, y, q, err)


@dataclass(frozen=True)
class PairResponse:
    reference: gw.Reference
    pairs: tuple
    separate: Response
    coherent: Response


def helium_response(ref):
    """One-boson neutral projection for a 1s² parent, without fitted shifts.

    For a monopole the two sources are electron scattering and minus
    the 1s hole field in the *same* intermediate channel. Higher ranks
    have no occupied-occupied leg. Opposite time-ordering (blocked)
    self-energy terms use a Hermitian on-shell average. B stays at
    TDHF. This is a restricted pole model, not a full GW functional
    derivative. Both controls retain the electron and hole self terms.
    """
    if ref.occupied != ((1, -1),) or ref.lmax < 1:
        raise ValueError("need a closed 1s pair and p virtuals")
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    orbitals = dict(zip(ref.keys, ref.spinors, strict=True))
    a, b = rpa._ph_kernels(pairs, orbitals, ref.cache, 2)
    d = rpa._dipole_vector(pairs, orbitals, ref.cache.bsp_data)
    energy = ref.energies
    ids = [ref.keys.index(p) for p, _ in pairs]
    a += np.diag(energy[ids] - energy[0])
    common = []
    joint = []
    separate = []
    for k, omega, fields in _modes(ref):
        angular = _angular(ref, -1, k)
        ms = np.flatnonzero(angular)
        # Opposite (virtual) poles of the removed electron.
        allowed = ms[ms > 0]
        if len(allowed):
            w = gw._vertices(ref, 0, allowed, fields) * angular[allowed, None]
            correction = np.sum(w * w / (energy[allowed, None] - energy[0] + omega))
            a += correction * np.eye(len(a))
        for order in (1, -2):
            loc = tuple(j for j, i in enumerate(ids) if ref.keys[i][1] == order)
            ps = [ids[j] for j in loc]
            coeff = _angular(ref, order, k)
            if coeff[0]:
                c = _couplings(ref, ps, np.array([0]), fields, coeff)[:, 0, :]
                t = (c / (energy[ps, None] - energy[0] + omega)) @ c.T
                a[np.ix_(loc, loc)] += (t + t.T) * 0.5
            inter = np.flatnonzero(coeff)
            inter = inter[inter > 0]
            if not len(inter):
                continue
            u = _couplings(ref, ps, inter, fields, coeff)
            poles = (energy[inter, None] - energy[0] + omega).ravel()
            electron = Block(poles, u.reshape(len(ps), -1))
            if k:
                common.append((loc, electron))
                continue
            if list(inter) != ps:
                raise ArithmeticError("incomplete monopole sector")
            hh = (fields @ ref.density([(0, 0)])[0]) * angular[0]
            hole = np.eye(len(ps))[:, :, None] * hh
            separate.extend(
                ((loc, electron), (loc, Block(poles, hole.reshape(len(ps), -1))))
            )
            both = Block(poles, (u - hole).reshape(len(ps), -1))
            joint.append((loc, both))
    return PairResponse(
        ref,
        pairs,
        Response(a, b, d, tuple(common + separate)),
        Response(a, b, d, tuple(common + joint)),
    )
