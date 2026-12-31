"""Finite-frequency orbital projection of the direct-ring GW response.

For a frozen 1s² DHF spectrum let G_U(t,t')=U(t) G0(t,t') U†(t').
Take both variations of the dRPA ring action on these unitary paths.
First-order subtraction leaves the Hartree and Fock diagrams in TDHF.
The fixed-screening control retains Wc δ²P only. The full Hessian also
contains W δP W δP once, with no separate GW shift or screened ladder.

The tangent covers all E1 ph/hp rotations on the supplied reference,
not arbitrary two-time changes of G. Stationarity holds by parity in
this odd tangent. Scalar orbital relaxation and a stationary GW ground
state are outside this projection. Energies in Ha, dipoles in bohr.
"""

from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy import linalg as la
from scipy.sparse import coo_matrix

from atomx.angular.coefficients import ckm
from atomx.methods import dyson_spinor as ds
from atomx.methods import gw_vertex, gw_vertex_columns, rpa, spinor_bse
from atomx.methods import spinor_gw as gw


def _geometry(ref):
    if ref.occupied != ((1, -1),) or ref.lmax < 1:
        raise ValueError("require 1s² and E1 virtuals")
    if not np.all(ref.energies[1:] > ref.energies[0]):
        raise ValueError("positive particle-hole gaps required")
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    radial, orders, m = gw_vertex._states(ref)
    external = [ref.keys.index(p) for p, h in pairs]
    rotations = []
    for k, i in enumerate(external):
        for t, coef in rpa._ph_tensor(ref.keys[i][1], -1, 2):
            a, b = (int(np.flatnonzero((radial == j) & (m == t))[0]) for j in (i, 0))
            rotations.extend(((a, b, k, coef), (b, a, k + len(pairs), -coef)))
    occ = radial == 0
    # Build only opposite-occupation pairs. For each magnetic transfer
    # these are the nonzero rows of the independent polarization.
    h = np.flatnonzero(occ)
    p = np.flatnonzero(~occ)
    pos, neg = np.repeat(p, len(h)), np.tile(h, len(p))
    i, j = np.r_[pos, neg], np.r_[neg, pos]
    sectors = {}
    for q in np.unique(m[i] - m[j]):
        if q >= 0:
            active = m[i] - m[j] == q
            sectors[int(q)] = (i[active], j[active])
    return pairs, rotations, (radial, orders, m), sectors


def _mix(i, j, rotations, n):
    """ad_T maps a directed ph state to pp and hh states only.

    Column t*n+a changes active pair t along coordinate a. Replacing
    a by its backward partner gives the conjugate-time generator.
    """
    pos = {}
    rows = []
    cols = []
    val = []
    for r, s, k, c in rotations:
        for indices, sign in (
            (np.flatnonzero(i == s), 1),
            (np.flatnonzero(j == r), -1),
        ):
            for t in indices:
                key = (r, j[t]) if sign == 1 else (i[t], s)
                rows.append(pos.setdefault(key, len(pos)))
                cols.append(t * n + k)
                val.append(sign * c)
    mix = coo_matrix((val, (rows, cols)), shape=(len(pos), len(i) * n)).tocsr()
    return np.array(list(pos)).T, mix


def _charges(states, indices, l):
    rad, k, m = states
    i, j = indices
    factor = np.array(
        [
            ckm(int(k[x]), int(m[x]), int(k[y]), int(m[y]), l, int(m[x] - m[y]))
            for x, y in zip(i, j, strict=True)
        ]
    )
    active = np.flatnonzero(factor)
    rows = np.sort(np.column_stack((rad[i[active]], rad[j[active]])), axis=1)
    pairs, inverse = np.unique(rows, axis=0, return_inverse=True)
    return active, pairs, inverse.ravel(), factor[active]


def _field(ref, states, indices, l, mix=None, *, tagged=False):
    """Columns for each distinct radial density, weighted by angular factors."""
    ids, pairs, cols, coef = _charges(states, indices, l)
    if not len(ids):
        return None
    mat = coo_matrix((coef, (ids, cols)), shape=(len(indices[0]), len(pairs))).tocsr()
    if mix is not None:
        mat = mix.T @ mat
    result = mat, ref.density(pairs)
    return (*result, pairs.tobytes()) if tagged else result


def _phase(ref, states, rotations, d):
    """Lift the dipole boost to all virtual states in the projected basis.

    The projection c maps (d,-d) to one. The remaining directions are
    Frobenius-orthogonal to the boost and retain pure ph transport.
    """
    rad, k, m = states
    if not d @ d > 0:
        raise ValueError("empty dipole direction")
    c = np.r_[d, -d] / (2 * (d @ d))
    dip = gw_vertex_columns._dipoles(ref)
    pp = np.zeros((len(m), len(m)))
    for t in np.unique(m):
        ids = np.flatnonzero((m == t) & (rad != 0))
        for a in np.unique(k[ids]):
            ia = ids[k[ids] == a]
            for b in np.unique(k[ids]):
                angular = ckm(int(a), int(t), int(b), int(t), 1, 0)
                if angular:
                    ib = ids[k[ids] == b]
                    pp[np.ix_(ia, ib)] = (
                        np.sqrt(3) * angular * dip[np.ix_(rad[ia], rad[ib])]
                    )
    if not np.allclose(pp, pp.T, atol=1e-12, rtol=0):
        raise ArithmeticError("asymmetric projected coordinate")
    # [pp, T_forward-T_backward] is a ph orbital rotation. Its
    # contraction with the spherical gradient selects precisely κ=−1.
    scalar = []
    slices = np.unique(rad[(k == -1) & (rad != 0)])
    coefficients = np.zeros((len(slices), len(d)))
    for i, idx in enumerate(slices):
        for t in (-1, 1):
            a, h = (int(np.flatnonzero((rad == j) & (m == t))[0]) for j in (idx, 0))
            scalar.extend(((a, h, i, 1.0), (h, a, i, -1.0)))
            for y, z, b, value in rotations:
                if z == h:
                    coefficients[i, b] += 0.5 * pp[a, y] * value
    return c, pp, scalar, coefficients


def _phase_derivative(ref, states, active, q, phase, l, v, leg, reverse):
    """Exact additional contact and commutator terms of the lifted path."""
    c, pp, scalar, coeff = phase
    i, j = active
    r = pp[np.ix_(i, i)] * (j[:, None] == j) - (i[:, None] == i) * pp[np.ix_(j, j)]
    # Do not drop the scalar gradient of the nonstationary reference
    # in the Baker-Campbell-Hausdorff cross term.
    grad = np.zeros(len(coeff))
    if scalar:
        other, mix = _mix(i, j, scalar, len(coeff))
        for rank in range(q // 2, ref.lmax + 1):
            a = _field(ref, states, active, rank)
            if a is None:
                continue
            b = _field(ref, states, other, rank, mix)
            if b is None:
                continue
            mat, rho = a
            fields = gw._fields(rho, ref.cache.get_coulomb_factors(rank))
            source, sigma = b
            part = (source @ (sigma @ fields.T)) @ mat.T
            grad += np.einsum("ij,ibj->b", l, part.reshape(len(i), len(coeff), -1))

    def contact(f, quadratic):
        shift = np.outer(c, f - f[reverse])
        return shift + shift.T + quadratic * np.outer(c, c)

    lr = l @ r
    vr = v @ r
    f = -np.einsum("ji,aij->a", lr, leg) - 0.25 * np.r_[grad @ coeff, -grad @ coeff]
    fixed = contact(f, -2 * np.sum(lr * vr))
    induced = contact(np.einsum("ij,aij->a", lr, leg), 2 * np.sum(lr * vr.T))
    return fixed, induced, vr


def _modes(v, delta):
    """Residues of (zJ−A)⁻¹. No truncation of optically dark internal modes."""
    j = np.sign(delta)
    a = np.diag(abs(delta)) + v
    root = la.cholesky(a, lower=True)
    w, q = la.eigh((root.T * j) @ root, driver="evd")
    u = la.solve_triangular(root.T, q, lower=False) * np.sqrt(abs(w))
    defect = max(
        np.max(abs(u.T @ (j[:, None] * u) - np.diag(np.sign(w)))),
        np.max(abs((a @ u - j[:, None] * u * w) / np.maximum(1, abs(w)))),
    )
    if not defect < 1e-7:
        raise ArithmeticError("inconsistent ring eigenmodes")
    return w, u


def _local(ref, states, active, other, mix, q, n):
    """Return v and the one-leg Coulomb derivative plus rank density factors."""
    nt = len(active[0])
    v = np.zeros((nt, nt))
    leg = np.zeros((nt * n, nt))
    factors = []
    for l in range(q // 2, ref.lmax + 2):
        a = _field(ref, states, active, l)
        b = _field(ref, states, other, l, mix, tagged=True)
        if b is not None:
            factors.append((l, *b))
        if a is not None:
            c, rho = a
            fields = gw._fields(rho, ref.cache.get_coulomb_factors(l))
            v += (c @ (rho @ fields.T)) @ c.T
            if b is not None:
                d, sigma, _ = b
                leg += (d @ (sigma @ fields.T)) @ c.T
    return v, leg.reshape(nt, n, nt).transpose(1, 0, 2), factors


def _dense_contact(ref, factors, weight, n):
    """Trace of the integrated interacting bubble against M†vM."""
    nt = len(weight)
    out = np.zeros((n, n))
    for l, mat, density, _ in factors:
        # The trace is over active transitions. Never form the dense
        # Coulomb matrix between the quadratic number of inactive pairs.
        field = gw._fields(density, ref.cache.get_coulomb_factors(l))
        rows = mat.tocsr()
        mask = np.flatnonzero((np.diff(rows.indptr) != 0).reshape(nt, n).any(axis=1))
        if not len(mask):
            continue
        projected = weight[np.ix_(mask, mask)]
        columns = rows[(mask[:, None] * n + np.arange(n)).ravel()]
        for start in range(0, density.shape[1], 192):
            sl = slice(start, start + 192)
            a = (columns @ density[:, sl]).reshape(len(mask), -1)
            b = (columns @ field[:, sl]).reshape(len(mask), n, -1)
            weighted = (projected @ a).reshape(b.shape)
            out += np.einsum("iap,ibp->ab", b, weighted, optimize=True)
    return out


@nb.njit(cache=True)
def _trace(rows, cols, radial, mat, weight, v, n, out):
    for u in range(len(rows)):
        t = rows[u]
        r = radial[u]
        a = cols[u]
        w = mat[u]
        for j in range(len(rows)):
            out[a, cols[j]] += weight[t, rows[j]] * w * mat[j] * v[r, radial[j]]


def _contact(ref, factors, weight, n, bank):
    """Trace of the integrated interacting bubble against M†vM."""
    out = np.zeros((n, n))
    for l, mat, density, key in factors:
        # bank is local to this build and this spinor snapshot. The
        # ordered pairs and rank, not q, determine the radial Gram.
        if (l, key) in bank:
            v = bank[l, key]
        else:
            field = gw._fields(density, ref.cache.get_coulomb_factors(l))
            v = density @ field.T
            if v.nbytes + sum(x.nbytes for x in bank.values()) <= 64 * 2**20:
                bank[l, key] = v
        coords = mat.tocsr().tocoo()
        t, a = divmod(coords.row, n)
        _trace(t, a, coords.col, coords.data, weight, v, n, out)
    return out


def _poles(e, f, v):
    return ds.Block((e[:, None] + f).ravel(), v.reshape(len(v), -1))


def _channels(v, delta, parity):
    """The undifferentiated interaction conserves transition parity."""
    u = np.zeros_like(v)
    blocks = []
    for label in np.unique(parity):
        ids = np.flatnonzero(parity == label)
        w, r = _modes(v[np.ix_(ids, ids)], delta[ids])
        u[np.ix_(ids, ids)] = r
        blocks.append((ids, w, r))
    return u, blocks


def _couple(leg, channels, delta, reverse, split):
    """Only opposite-parity modes couple via either E1 insertion."""
    joint, control = [], []
    for a, (i, wi, ui) in enumerate(channels):
        for b, (j, wj, uj) in enumerate(channels):
            if split and a == b:
                continue
            up = ui[:, wi > 0]
            um = uj[:, wj < 0]
            ep = wi[wi > 0]
            em = -wj[wj < 0]
            di, dj = delta[i], delta[j]
            x = leg[:, j[:, None], i].transpose(0, 2, 1)
            y = leg[reverse[:, None, None], i[None, :, None], j[None, None, :]]
            left = up.T @ np.ascontiguousarray(x)
            right = np.ascontiguousarray(y) @ um
            joint.append(_poles(ep, em, left @ um + up.T @ right))
            control.append(_poles(ep, -dj[dj < 0], left[:, :, dj < 0]))
            control.append(_poles(di[di > 0], em, right[:, di > 0, :]))
    return joint, control


def _sector(ref, states, active, rotations, q, n, phase, split, bank):
    radial = states[0]
    i, j = active
    delta = ref.energies[radial[i]] - ref.energies[radial[j]]
    other, mix = _mix(i, j, rotations, n)
    v, leg, factors = _local(ref, states, active, other, mix, q, n)
    parity = np.zeros(len(i), int)
    if split:
        parity = np.array(
            [rpa.l_of_kappa(int(z)) % 2 for z in states[1][i]]
        ) ^ np.array([rpa.l_of_kappa(int(z)) % 2 for z in states[1][j]])
    u, channels = _channels(v, delta, parity)
    # Positive and negative q blocks are equal by rotational symmetry
    # (a pi rotation around y changes the sign of BOTH axial insertions).
    multiplicity = 1 if q == 0 else 2
    reverse = np.roll(np.arange(n), n // 2)
    l = (u @ u.T - np.eye(len(v))) * (0.25 * multiplicity)
    norm = -(l @ v + v @ l) * 0.5
    overlap = (mix.T @ mix).tocoo()
    x, a = divmod(overlap.row, n)
    y, b = divmod(overlap.col, n)
    fixed = np.zeros((n, n))
    np.add.at(fixed, (a, b), norm[x, y] * overlap.data)
    total = fixed + (
        _contact(ref, factors, l, n, bank)
        if split
        else _dense_contact(ref, factors, l, n)
    )

    def both(h):
        return h + h[np.ix_(reverse, reverse)]

    fixed = both(fixed)
    total = both(total)
    if phase is not None:
        base, extra, vr = _phase_derivative(
            ref, states, active, q, phase, l, v, leg, reverse
        )
        fixed += base
        total += base + extra
        # M -> M + c R in the active space, N -> N - c R.
        for a, scale in enumerate(phase[0]):
            leg[a] += scale * vr.T

    # M†v and vN are derivatives of the bra and ket in the rotated
    # interaction. For positive transfer B' = vM + N†v.
    leg *= np.sqrt(0.5 * multiplicity)
    joint, separate = _couple(leg, channels, delta, reverse, split)
    return total, joint, fixed, separate


@dataclass(frozen=True)
class Ring:
    """Response in (X,Y) with both time orders of every two-mode pole."""

    instantaneous: np.ndarray
    blocks: tuple
    dipole: np.ndarray

    @property
    def n(self):
        return len(self.dipole)

    @property
    def threshold(self):
        return min(t.poles.min() for t in self.blocks)

    def inverse(self, z):
        """Inverse response including -zJ. Diagonal positive block is A-z."""
        z = ds._retarded(z)
        n = self.n
        h = self.instantaneous - z * np.diag(np.repeat([1.0, -1.0], n))
        for block in self.blocks:
            forward = block.fold(z)
            h += forward
            h += np.roll(forward if z == 0 else block.fold(-z), (n, n), axis=(0, 1))
        return h

    def alpha(self, z):
        d = np.tile(self.dipole, 2)
        return d @ la.solve(self.inverse(z), d, assume_a="sym") / 3

    @property
    def fsum(self):
        """Complete high-frequency moment, including the auxiliary spectrum."""
        d = np.r_[self.dipole, -self.dipole]
        return d @ self.instantaneous @ d / 3

    def adiabatic(self):
        """Use K(0) at all transfers as a frequency-free control."""
        h = self.inverse(0)
        return spinor_bse.solve(
            h[: self.n, : self.n], h[: self.n, self.n :], self.dipole
        )

    def _root(self, ordinal, seed):
        n = self.n
        bot, top = 0.0, self.threshold
        z = seed if 0 < seed < top else top / 2
        for _ in range(56):
            if not bot < z < top:
                raise ValueError("no resolved subthreshold root")
            h = self.inverse(z)
            back = -la.solve(h[n:, n:], h[n:, :n], assume_a="pos")
            e, x = ds._eigenpair(h[:n, :n] + h[:n, n:] @ back, ordinal)
            y = back @ x
            a = np.r_[x, y]
            b = np.r_[y, x]
            aux = sum(
                la.norm(t.lift(z, a)) ** 2 - la.norm(t.lift(-z, b)) ** 2
                for t in self.blocks
            )
            norm = x @ x - y @ y + aux
            if not norm > 0:
                raise ArithmeticError("negative response metric")
            err = la.norm(h @ a)
            if err < 1e-10 * max(1, z):
                return z, x / np.sqrt(norm), y / np.sqrt(norm), aux / norm, err
            if e > 0:
                bot = z
            else:
                top = z
            trial = z + e / norm
            z = trial if bot < trial < top else (bot + top) / 2
        raise ArithmeticError("unconverged pole")

    def lowest(self, count=4):
        """Resolve the requested positive poles below the two-mode threshold."""
        if type(count) is not int or not 1 <= count <= self.n:
            raise ValueError("invalid count")
        seed = self.adiabatic().omega
        result = [self._root(i, seed[i]) for i in range(count)]
        w, x, y, q, err = (np.stack(z, axis=-1) for z in zip(*result, strict=True))
        if (np.diff(w) <= 1.0e-10).any():
            raise ArithmeticError("unresolved or degenerate roots")
        return ds.Lines(w, 2 / 3 * w * (self.dipole @ (x + y)) ** 2, x, y, q, err)


@dataclass(frozen=True)
class Response:
    """Alternative kernels on one and the same orbital path."""

    reference: gw.Reference
    pairs: tuple
    tdhf: spinor_bse.Excitations
    fixed: Ring
    full: Ring
    transport: str
    split: bool

    def induced(self, z):
        """W δP W δP increment in the inverse response at fixed transfer."""
        return self.full.inverse(z) - self.fixed.inverse(z)


def build(ref, *, transport="ph", split=True, max_bytes=4 * 2**30):
    """E1 response with fixed and varied screening under the same rotations.

    transport="ph" varies only particle-hole rotations. "boost" also
    transports the virtual sector along the collective dipole phase.
    split=False runs the unsplit magnetic and dense trace oracle.
    The conservative allocation estimate covers the kernel arrays only.
    No state, angular sector or small coupling is deleted to fit the budget.
    """
    if type(split) is not bool:
        raise TypeError("split must be boolean")
    if transport not in ("ph", "boost"):
        raise ValueError("unknown virtual transport")
    pairs, rotations, states, sectors = _geometry(ref)
    n = 2 * len(pairs)
    ws = ref.cache.bsp_data
    nt = max(len(i) for i, j in sectors.values())
    estimate = 8 * (
        n * sum(len(i) ** 2 for i, j in sectors.values())
        + 7 * n * nt**2
        + n * nt * (6 * ws["ns"] * ws["ksp"] + 3 * 192)
    )
    if split:
        # At most n times the number of active virtual orbitals per
        # multipole, plus 1s-1s. Extra memory for the current Gram and cache.
        estimate += 64 * 2**20 + 8 * (1 + n * (len(ref.keys) - 1) // 2) ** 2
    if not estimate <= max_bytes:
        raise MemoryError(f"ring kernel estimate {estimate} exceeds {max_bytes}")
    orbitals = dict(zip(ref.keys, ref.spinors, strict=True))
    a, b = rpa._ph_kernels(pairs, orbitals, ref.cache, 2)
    a += np.diag([ref.energies[ref.keys.index(p)] - ref.energies[0] for p, h in pairs])
    d = rpa._dipole_vector(pairs, orbitals, ws)
    phase = _phase(ref, states, rotations, d) if transport == "boost" else None
    h = np.block([[a, b], [b, a]])
    fixed, total = h.copy(), h.copy()
    control = []
    joint = []
    bank = {}
    for q, active in sectors.items():
        add, t, base, f = _sector(
            ref, states, active, rotations, q, n, phase, split, bank
        )
        total += add
        fixed += base
        control.extend(f)
        joint.extend(t)
    for x in (fixed, total):
        if not np.allclose(x, x.T, rtol=0, atol=1e-9):
            raise ArithmeticError("asymmetric response")
    if not control or not joint:
        raise ValueError("need both even and odd intermediate sectors")
    return Response(
        ref,
        pairs,
        spinor_bse.solve(a, b, d),
        Ring(fixed, tuple(control), d),
        Ring(total, tuple(joint), d),
        transport,
        split,
    )
