"""Feshbach self-energy and matched dipole in a contracted He-like DC space.

The even ground state and odd response use one no-pair projection. The
primary sector has exactly one reference 1s. All remaining configurations
enter the pole operator and the transition source in the same metric.
This replaces the independent boson approximation; do not add GW shifts.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy import linalg as la
from scipy.sparse.linalg import LinearOperator, eigsh

from atomx.angular.coefficients import reduced_C_jj as c
from atomx.angular.wigner import wigner_3j
from atomx.methods import mbpt, rpa
from atomx.methods import spinor_gw as gw
from atomx.numerics.radial_workspace import eval_orbital_pair


def _values(spinors, ws):
    return np.array(
        [np.stack(eval_orbital_pair(p, q, ws)).reshape(2, -1) for p, q in spinors]
    )


def _contract(f, potential, k, n, *, residual_p=False):
    """Occupied 1s, low ionic eigenstates and positive-space Coulomb Sturmians."""
    z = f.nuclear_charge
    ws = f.cache.bsp_data
    ids = [i for i, p in enumerate(f.keys) if p[1] == k]
    if len(ids) < n:
        raise ValueError("insufficient radial space")
    spin = f.spinors[ids]
    x = spin.reshape(len(ids), -1)
    h, s = rpa.build_dirac_matrices(ws["ns"], k, z, ws, potential)
    h = x @ h @ x.T
    h = (h + h.T) * 0.5
    r = ws["gr"].ravel()
    values = _values(spin, ws).reshape(len(ids), -1)
    v = (values * np.tile(ws["grw"].ravel() / r, 2)) @ values.T
    start = int(k == -1)
    core = h[start:, start:]
    metric = v[start:, start:]
    # Generalized Sturm problem in the positive space at the nonrelativistic
    # 1s energy. Subtracting the nuclear attraction defines the free part.
    _, basis = la.eigh(core + z * metric + np.eye(len(core)) * (z * z / 2), metric)
    # The asymptotic 1/r monopole changes the choice of four diffuse
    # p orbitals only. Project the unmodified one-body operator below.
    tail = core + metric if residual_p and k in (1, -2) else core
    _, low = la.eigh(tail, subset_by_index=(0, 3))
    candidates = np.column_stack([low, basis[:, : n - 4 - start]])
    q, tri = la.qr(candidates, mode="economic")
    if min(abs(tri.diagonal())) < 1e-10:
        raise ArithmeticError("rank-deficient contraction")
    transform = la.block_diag(np.eye(1), q) if start else q
    y = transform.T @ x
    if np.max(abs(y @ s @ y.T - np.eye(n))) > 1e-7:
        raise ArithmeticError("contracted metric")
    return y.reshape(n, 2, -1), transform.T @ h @ transform


def _channels(keys, j):
    return [
        (a, b)
        for a, b in combinations_with_replacement(keys, 2)
        if (rpa.l_of_kappa(a) + rpa.l_of_kappa(b)) % 2 == j
        and abs(abs(a) - abs(b)) <= j <= abs(a) + abs(b) - 1
    ]


def _coefficient(a, b, r, s, j, k):
    angular = c(a, r, k) * c(b, s, k)
    if not angular:
        return 0.0
    return mbpt._recouple_table(
        *(rpa.twoj(t) for t in (a, b, r, s)), 2 * j, {k: angular}
    )


def _build(f, spin, h, j):
    """Coulomb pair action on normalized antisymmetric two-electron CSFs."""
    channels = _channels(list(h), j)
    n = len(spin[-1])
    eye = np.eye(n)
    full = np.arange(n * n)
    if j:
        ids = full
        scale = np.ones_like(full, float)
    else:
        i, t = np.triu_indices(n)
        ids = n * i + t
        scale = 1 / np.sqrt(1.0 + (i == t))
    size = len(ids)
    norm = np.outer(scale, scale)
    mat = np.zeros((size * len(channels),) * 2)
    blocks = [slice(i * size, (i + 1) * size) for i in range(len(channels))]

    def reduce_pair(t):
        return t if j else t[np.ix_(ids, ids)] * norm

    for (a, b), block in zip(channels, blocks, strict=True):
        one = np.kron(h[a], eye) + np.kron(eye, h[b])
        if a == b:
            one += one.reshape(n, n, n, n).swapaxes(2, 3).copy().reshape(n * n, n * n)
        mat[block, block] = reduce_pair(one)

    # Radial products are independent of multipole rank. Only the
    # potential bank needs to be rebuilt at each k.
    density = {}
    for k in range(2 * f.lmax + 1):
        field = {}
        for ii, jj in combinations_with_replacement(range(len(channels)), 2):
            a, b = channels[ii]
            r, s = channels[jj]
            sign = -((-1) ** (abs(r) + abs(s) - 1 - j))
            for left, right, factor, exchange in ((r, s, 1, False), (s, r, sign, True)):
                coef = _coefficient(a, b, left, right, j, k) * factor
                if not coef:
                    continue
                pairs = ((a, left), (b, right))
                for u, v in pairs:
                    if (u, v) not in density:
                        rho = gw._density(
                            np.concatenate((spin[u], spin[v])),
                            np.column_stack((full // n, full % n + n)),
                            f.cache.bsp_data["ksp"],
                        )
                        density[u, v] = rho
                if pairs[1] not in field:
                    field[pairs[1]] = gw._fields(
                        density[pairs[1]], f.cache.get_coulomb_factors(k)
                    )
                product = density[pairs[0]] @ field[pairs[1]].T
                cube = product.reshape(n, n, n, n).transpose(0, 2, 1, 3)
                if exchange:
                    cube = cube.swapaxes(2, 3)
                mat[blocks[ii], blocks[jj]] += coef * reduce_pair(
                    cube.reshape((n * n,) * 2)
                )
        field.clear()
    for i, b in enumerate(blocks):
        if not np.allclose(mat[b, b], mat[b, b].T, atol=1e-10, rtol=1e-12):
            raise ArithmeticError("asymmetric pair action")
        for a in blocks[i + 1 :]:
            mat[a, b] = mat[b, a].T
    return channels, mat


def _dipole_factor(a, b, first):
    """Coupled J=0 → 1 dipole with spectator on the other leg, M=0."""
    ja, jb = map(rpa.twoj, (a, b))
    g = jb if first else ja
    u, v = (ja, jb) if first else (jb, ja)
    value = 0.0
    for m in range(-min(ja, jb), min(ja, jb) + 1, 2):
        t = m if first else -m
        value += (
            rpa.clebsch_gordan(ja, m, jb, -m, 2, 0)
            * rpa.clebsch_gordan(g, m, g, -m, 0, 0)
            * (-1) ** ((u - t) // 2)
            * wigner_3j(u, 2, v, -t, 0, t)
        )
    return np.sqrt(6) * value * (c(a, b, 1) if first else c(b, a, 1))


def _radial_pairs(n, even, ground):
    """Unpack normalized J=0 CSFs to ordered radial pairs."""
    g = {}
    idx = np.triu_indices(n)
    for (a, _), t in zip(even, np.split(ground, len(even)), strict=True):
        v = np.zeros((n, n))
        v[idx] = t / np.sqrt(2)
        v = v + v.T
        v[np.diag_indices(n)] /= np.sqrt(2)
        g[a] = v
    return g


def _dipole(f, spin, even, odd, ground):
    n = len(spin[-1])
    g = _radial_pairs(n, even, ground)
    ws = f.cache.bsp_data
    values = {k: _values(x, ws).reshape(n, -1) for k, x in spin.items()}
    weight = np.tile((ws["gr"] * ws["grw"]).ravel(), 2)
    out = []
    for a, b in odd:
        d = (values[a] * weight) @ values[b].T
        out.append(
            (
                _dipole_factor(a, b, True) * d @ g[b]
                + _dipole_factor(a, b, False) * g[a] @ d
            ).ravel()
        )
    return np.concatenate(out)


def _lowest(h, count, shift):
    n = len(h)
    if type(count) is not int or not 0 < count < n:
        raise ValueError("invalid root count")
    a = la.cho_factor(h - np.eye(n) * shift)
    inv = LinearOperator(
        h.shape, matvec=lambda x: la.cho_solve(a, x, check_finite=False), dtype=float
    )
    # Reproducible starts in every channel. Never project out a dark state.
    w, x = eigsh(
        h,
        k=count,
        sigma=shift,
        OPinv=inv,
        v0=np.random.default_rng(0).normal(size=n),
        tol=1e-13,
    )
    err = np.max(la.norm(h @ x - x * w, axis=0))
    if not err < 1e-7:
        raise ArithmeticError("pair residual")
    return w, x, err


@dataclass(frozen=True)
class Transition:
    """Frequency-dependent projection in the original odd-parity basis."""

    reference: gw.Reference
    channels: tuple
    spinors: dict
    energy: float
    ground: np.ndarray
    h: np.ndarray
    source: np.ndarray
    primary: np.ndarray
    ground_residual: float
    ionization: float
    removal_weight: float

    def fold(self, z):
        """Return inverse projected Green function, dressed dipole and Q background."""
        z = complex(z)
        if not np.isfinite(z) or z.imag < 0:
            raise ValueError("invalid frequency")
        if z.imag == 0:
            z = z.real
        p = self.primary
        q = ~p
        block = self.h[np.ix_(p, q)]
        t = la.solve(
            z * np.eye(q.sum()) - self.h[np.ix_(q, q)],
            np.column_stack((block.T, self.source[q])),
            assume_a="sym",
        )
        h = z * np.eye(p.sum()) - self.h[np.ix_(p, p)] - block @ t[:, :-1]
        d = self.source[p] + block @ t[:, -1]
        return h, d, self.source[q] @ t[:, -1]

    def solve(self, count=4, *, audit=0):
        """Positive poles with total normalization and coherent strength.

        For the first audit roots independently reconstruct the nonlinear
        inverse, source and normalization using the eliminated Q space.
        """
        if type(audit) is not int or not 0 <= audit <= count:
            raise ValueError("invalid audit count")
        w, x, res = _lowest(self.h, count, 0.0)
        d = self.source
        p = self.primary
        amplitude = d @ x
        leading = d[p] @ x[p]
        weight = np.sum(x[p] ** 2, axis=0)
        checks = []
        for i in range(audit):
            m, vertex, _ = self.fold(w[i])
            xp = x[p, i]
            # d/dw [w-Hpp-Sigma] = I + Hpq (w-Hqq)^(-2) Hqp.
            rhs = self.h[np.ix_(~p, p)] @ xp
            q = la.solve(
                w[i] * np.eye((~p).sum()) - self.h[np.ix_(~p, ~p)], rhs, assume_a="sym"
            )
            checks.append(
                [
                    la.norm(m @ xp),
                    abs(vertex @ xp - amplitude[i]),
                    abs(weight[i] + q @ q - 1),
                ]
            )
        if checks and not np.max(checks) < 1e-7:
            raise ArithmeticError("folded amplitude or metric")
        return dict(
            audit=np.array(checks),
            omega=w,
            strength=2 / 3 * w * amplitude**2,
            primary_weight=weight,
            primary_strength=2 / 3 * w * leading**2,
            interference=4 / 3 * w * leading * (amplitude - leading),
            fsum=2 / 3 * d @ self.h @ d,
            alpha=2 / 3 * d @ la.solve(self.h, d, assume_a="pos"),
            residual=res,
        )


def build(result, *, lmax, radial, residual_p=False, max_bytes=2**31):
    """No-pair Galerkin reference for 1s². radial counts orbitals per kappa.

    Set residual_p to generate the low p contraction in the asymptotic
    Z-1 field. Both choices use the original nuclear potential and full
    pair interaction for the many-body Hamiltonian. Energies in Hartree.
    """
    if not isinstance(residual_p, bool):
        raise TypeError("residual_p must be boolean")
    if type(radial) is not int or radial < 6 or type(lmax) is not int or lmax < 1:
        raise ValueError("require radial>=6 and lmax>=1")
    # Dense pair matrices plus all possible radial density/field banks
    # at one rank. This budgets the pair stage, not process-wide RSS.
    ws = result._bsp_data
    channels = 2 * lmax + 1
    dim = max((3 * lmax - 1) * radial**2, channels * radial * (radial + 1) // 2)
    estimate = 8 * (5 * dim**2 + 2 * channels**2 * radial**2 * ws["ns"] * ws["ksp"])
    if not estimate <= max_bytes:
        raise MemoryError(f"pair stage estimate {estimate} exceeds {max_bytes}")
    f = gw.reference(result, lmax=lmax)
    if f.occupied != ((1, -1),):
        raise ValueError("require 1s²")
    grid = f.cache.bsp_data["gr"]
    pot = gw.projected_poles.SampledNuclearPotential(
        grid,
        np.array([result._nuclear_potential(r) for r in grid.flat]).reshape(grid.shape),
    )
    spin = {}
    h = {}
    for k in dict.fromkeys(t[1] for t in f.keys):
        spin[k], h[k] = _contract(f, pot, k, radial, residual_p=residual_p)
    even, g = _build(f, spin, h, 0)
    e, y, err = _lowest(g, 1, 2 * min(la.eigvalsh(a)[0] for a in h.values()))
    del g
    odd, t = _build(f, spin, h, 1)
    t[np.diag_indices_from(t)] -= e[0]
    source = _dipole(f, spin, even, odd, y[:, 0])
    p = np.concatenate(
        [np.repeat((np.arange(radial) == 0) & (a == -1), radial) for a, _ in odd]
    )
    # Integrated removal weight per electron into the ionic 1s doublet.
    # The final one-body ion uses exactly the same positive projector.
    ion, orbital = la.eigh(h[-1], subset_by_index=(0, 0))
    g_s = _radial_pairs(radial, even, y[:, 0])[-1]
    weight = float(la.norm(g_s @ orbital[:, 0]) ** 2)
    return Transition(
        f,
        tuple(odd),
        spin,
        float(e[0]),
        y[:, 0],
        t,
        source,
        p,
        err,
        float(ion[0] - e[0]),
        weight,
    )
