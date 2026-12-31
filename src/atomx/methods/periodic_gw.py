"""Linearized quasiparticle self-consistent GW and optical singlet BSE.

Hartree atomic units. Spin-unpolarized, gapped norm-conserving bands on
a complete uniform mesh. Closed projected band space, unit QP weights in
G and P. The reference density is the KS density, the bare Hamiltonian
is H_KS minus the supplied XC operator. No empirical scissor or damping
in the self-energy integral. See docs/gw_p0/cycle.md for the head limit.
"""

from dataclasses import dataclass
from itertools import product

import numba as nb
import numpy as np
from scipy import linalg as la

from atomx.embedding import band_bse
from atomx.embedding.density_vertices import q_partners, transition_density_q
from atomx.methods.finite_q import SignedPoles


def _adj(x):
    return x.conj().swapaxes(-1, -2)


def _herm(x):
    return (x + _adj(x)) * 0.5


def _check_herm(x, tag):
    if not np.allclose(x, _adj(x), atol=1e-9, rtol=1e-10):
        raise ValueError(f"non-Hermitian {tag}")


@dataclass(frozen=True)
class Transfer:
    """<m k+q|e^(i(q+G)r)|n k> sqrt(v/(V Nk)), in fixed KS coordinates."""

    partner: np.ndarray
    fields: np.ndarray
    vertex: np.ndarray
    head: int | None


@dataclass(frozen=True)
class Projection:
    energies: np.ndarray
    vxc: np.ndarray
    dipole: np.ndarray
    nocc: int
    volume: float
    transfers: tuple


@nb.njit(cache=True)
def _gather(left, right, indices, steps, lookup):
    """Stream complete matching PW rows. Unmatched Miller vectors are zero."""
    x = np.empty_like(left)
    y = np.empty_like(right)
    out = np.empty((len(steps), left.shape[1], right.shape[1]), dtype=np.complex128)
    for m, step in enumerate(steps):
        count = 0
        for j in range(len(indices)):
            i = lookup[indices[j] + step]
            if i >= 0:
                for t in range(left.shape[1]):
                    x[count, t] = left[i, t]
                    y[count, t] = right[j, t]
                count += 1
        out[m] = x[:count].T @ y[:count]
    return out


def _fast_vertex(a, b, fields, u):
    """Integer lookup padded for the full set of transfers, no FFT aliasing."""
    h = a.miller
    g = b.miller
    shifts = fields + u
    low = np.minimum(h.min(axis=0), g.min(axis=0) + shifts.min(axis=0))
    high = np.maximum(h.max(axis=0), g.max(axis=0) + shifts.max(axis=0))
    shape = high - low + 1
    if np.prod(shape.astype(object)) > 12 * max(len(h), len(g)):
        return transition_density_q(
            a.coefficients[:, 0], b.coefficients[:, 0], h, g, fields, wrap=u
        )
    index = np.full(np.prod(shape), -1, dtype=np.int64)
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    index[(h - low) @ stride] = np.arange(len(h))
    left = np.ascontiguousarray(a.coefficients[:, 0].conj().T, dtype=complex)
    right = np.ascontiguousarray(b.coefficients[:, 0].T, dtype=complex)
    out = _gather(left, right, (g - low) @ stride, shifts @ stride, index)
    return out.transpose(1, 2, 0)


def project(
    blocks, mesh, reciprocal, vxc, dipole, *, nocc, gmax, fast=True, max_bytes=2**31
):
    """Freeze PW density columns and the reference length operator.

    Supply the *full* scalar band matrices of Vxc and the three Cartesian
    position components (Nk, Nb, Nb, 3) in the input orbital gauge. At Γ
    the code takes the optical limit with this same operator. The energy
    convention for the one-body input is KS including Hartree and Vxc.
    """
    k = np.array([d.k_fractional for d in blocks])
    b = np.asarray(reciprocal, float)
    e = np.asarray([d.energy_ha for d in blocks])
    nk, nb = e.shape
    vxc = np.asarray(vxc)
    dipole = np.asarray(dipole)
    if (
        type(nocc) is not int
        or not 0 < nocc < nb
        or np.iscomplexobj(e)
        or vxc.shape != (nk, nb, nb)
        or dipole.shape != (nk, nb, nb, 3)
        or not np.isfinite(gmax)
        or gmax <= 0
        or b.shape != (3, 3)
        or np.linalg.det(b) == 0
        or any(not np.isfinite(t).all() for t in [b, e, vxc, dipole])
        or (np.diff(e, axis=1) < -1e-10).any()
        or e[:, nocc].min() <= e[:, nocc - 1].max()
    ):
        raise ValueError("require a gapped scalar KS projection")
    _check_herm(vxc, "Vxc")
    _check_herm(np.moveaxis(dipole, -1, 0), "dipole")
    for d in blocks:
        c = d.coefficients
        g = d.miller
        if (
            g.dtype.kind != "i"
            or np.max(np.abs(g.astype(float)), initial=0) > 2**30
            or g.shape != (len(g), 3)
            or len(np.unique(g, axis=0)) != len(g)
            or c.shape != (nb, 1, len(g))
            or not np.allclose(c[:, 0] @ _adj(c[:, 0]), np.eye(nb), rtol=0, atol=1e-8)
        ):
            raise ValueError(
                "require normalized scalar PW states with unique Miller vectors"
            )
    vol = (2 * np.pi) ** 3 / abs(np.linalg.det(b))
    if not np.isfinite(vol):
        raise ValueError("invalid cell")
    q_partners(k, mesh, np.zeros(3))
    transfers = []
    used = 0
    lookup = {}
    for step in product(*(range(t) for t in mesh)):
        q = np.asarray(step) / mesh
        p, wraps = q_partners(k, mesh, q)
        fields, cart = band_bse.g_sphere(b, q @ b, gmax)
        if not len(fields):
            raise ValueError("insufficient local fields")
        head = None
        if not any(step):
            head = int(np.flatnonzero((fields == 0).all(axis=1))[0])
            cart[head] = [1.0, 0.0, 0.0]
        weight = band_bse.coulomb(cart)
        if head is not None:
            radius = (6 * np.pi**2 / (vol * nk)) ** (1 / 3)
            weight[head] = 12 * np.pi / radius**2
        used += 16 * nk * nb**2 * len(fields)
        if used > max_bytes:
            raise MemoryError("GW vertex budget exceeded")
        t = np.empty((nk, nb, nb, len(fields)), complex)
        # The reversed density is the adjoint at the reversed physical
        # wavevector, even for complex states without time reversal.
        opposite = tuple((-np.array(step)) % mesh)
        shift = np.rint(q + np.array(opposite) / mesh).astype(int)
        reverse = t if step == opposite else lookup.get(opposite)
        if fast and reverse is not None:
            field_index = {tuple(g): i for i, g in enumerate(fields)}
            prev = fields if step == opposite else reverse.fields
            flips = np.array([field_index[tuple(g)] for g in -prev - shift])
        for i, j in enumerate(p):
            if fast and reverse is not None and (step != opposite or i > j):
                back = t if step == opposite else reverse.vertex
                t[i][:, :, flips] = back[j].conj().swapaxes(0, 1)
                continue
            a, d = blocks[j], blocks[i]
            t[i] = (
                _fast_vertex(a, d, fields, wraps[i])
                if fast
                else transition_density_q(
                    a.coefficients[:, 0],
                    d.coefficients[:, 0],
                    a.miller,
                    d.miller,
                    fields,
                    wrap=wraps[i],
                )
            )
        if head is not None:
            t[..., head] = np.eye(nb)
        if not (fast and step != opposite and reverse is not None):
            t *= np.sqrt(weight / (vol * nk))
        transfers.append(Transfer(p, fields, t, head))
        lookup[step] = transfers[-1]
    return Projection(e.copy(), vxc.copy(), dipole.copy(), nocc, vol, tuple(transfers))


def _rotate(q, u):
    return np.einsum(
        "kma,kmng,knb->kabg", u[q.partner].conj(), q.vertex, u, optimize=True
    )


def _dipole(model, u):
    return np.einsum("kma,kmnd,knb->kabd", u.conj(), model.dipole, u, optimize=True)


def _inverse(e, occ, rho, p, z, *, batch):
    de = e[p, :, None] - e[:, None, :]
    ng = rho.shape[-1]

    def both(a):
        return np.concatenate(
            (
                a[:, occ:, :occ].reshape(-1, *a.shape[3:]),
                a[:, :occ, occ:].reshape(-1, *a.shape[3:]),
            )
        )

    gaps = both(de)
    r = both(rho) * np.sqrt(2.0)
    if batch:
        # Interband vertices already include sqrt(v/V/Nk). Evaluate both signs.
        chi = np.empty((len(z), ng, ng), complex)
        adj = r.conj().T
        for start in range(0, len(z), 8):
            sl = slice(start, start + 8)
            w = np.sign(gaps) / (z[sl, None] - gaps)
            chi[sl] = adj @ (w[:, :, None] * r)
    else:
        chi = SignedPoles(gaps, r).evaluate(z)
    return np.linalg.inv(np.eye(ng) - chi)


def _dielectric(model, q, t, e, d, z, *, batch):
    if q.head is None:
        return _inverse(e, model.nocc, t, q.partner, z, batch=batch)
    # Leading optical limit: head ~ q, dielectric wings odd under q -> -q.
    # Average the inverse (including local fields), not the polarization.
    out = 0.0
    a = t.copy()
    scale = np.sqrt(4 * np.pi / (len(e) * model.volume))
    for axis in range(3):
        a[..., q.head] = 1j * d[..., axis] * scale
        out = out + _inverse(e, model.nocc, a, q.partner, z, batch=batch) / 3
    c = out[:, q.head, q.head].copy()
    out[:, :, q.head] = 0.0
    out[:, q.head, :] = 0.0
    out[:, q.head, q.head] = c
    return out


def _integrate(t, wc, prop, *, batch):
    """Convolve Wc with the internal propagator before closing external legs."""
    nk, nb, _, ng = t.shape
    if not batch:
        # Direct frequency loop, independent of the integration reordering.
        out = np.zeros((nk, nb, nb), complex)
        for w, fac in zip(wc, prop, strict=True):
            out += np.einsum(
                "kmig,gh,kmjh,km->kij", t.conj(), w.T, t, fac, optimize=True
            )
        return _herm(out)
    a = prop.reshape(len(wc), -1).T @ wc.reshape(len(wc), -1)
    y = t @ a.reshape(nk, nb, ng, ng)
    return _herm(np.einsum("kmig,kmjg->kij", t.conj(), y, optimize=True))


def _hartree(model, u):
    q = model.transfers[0]
    o = model.nocc
    change = u[:, :, :o] @ _adj(u[:, :, :o]) - np.diag(np.arange(u.shape[-1]) < o)
    delta = 2 * np.einsum("kij,kjig->g", change, q.vertex)
    delta[q.head] = 0
    return np.einsum("kijg,g->kij", q.vertex, delta.conj())


@dataclass(frozen=True)
class Update:
    h: np.ndarray
    z: np.ndarray
    exchange: np.ndarray
    correlation: np.ndarray
    hartree: np.ndarray
    mu: float


def update(model, h, *, nodes=32, batch=True):
    """One LQSGW update at the gap midpoint. Rebuild P, W, G and Hartree."""
    if h.shape != model.vxc.shape:
        raise ValueError("mismatched band spaces")
    _check_herm(h, "trial Hamiltonian")
    e, u = np.linalg.eigh(h)
    nk, nb = e.shape
    o = model.nocc
    lo, hi = e[:, o - 1].max(), e[:, o].min()
    if hi <= lo:
        raise ValueError("gap closed")
    mu = (lo + hi) / 2
    if type(nodes) is not int or nodes < 2:
        raise ValueError("invalid integration order")
    x, w = np.polynomial.legendre.leggauss(nodes)
    scale = np.sqrt((hi - lo) * (e.max() - e.min()))
    iw = 1j * scale * (1 + x) / (1 - x)
    weights = 2 * scale * w / (np.pi * (1 - x) ** 2)
    probe = np.r_[0j, iw]
    dip = _dipole(model, u)
    sx = np.zeros_like(h, dtype=complex)
    sc = np.zeros_like(sx)
    slope = np.zeros_like(sx)
    eye = np.eye(nb)
    for q in model.transfers:
        t = _rotate(q, u)
        inv = _dielectric(model, q, t, e, dip, probe, batch=batch)
        internal = mu - e[q.partner]
        # Integrate the static Wc piece analytically, avoiding a narrow
        # Lorentzian and a cancelling second-order pole near the band edge.
        g = 1 / (internal + iw[:, None, None])
        wc0 = inv[:1] - np.eye(t.shape[-1])
        dw = inv[1:] - inv[:1]
        sx -= np.einsum("kmig,kmjg->kij", t[:, :o].conj(), t[:, :o], optimize=True)
        sc -= _integrate(t, wc0, np.sign(internal[None]) * 0.5, batch=batch)
        sc -= _integrate(t, dw, g * weights[:, None, None], batch=batch)
        slope += _integrate(t, dw, g**2 * weights[:, None, None], batch=batch)
    # Transform back to the immutable KS gauge before mixing.
    sx = u @ sx @ _adj(u)
    sc = u @ sc @ _adj(u)
    values, vec = np.linalg.eigh(eye - slope)
    if values.min() < 1 - 1e-8:
        raise ArithmeticError("noncausal slope or unresolved contour")
    root = u @ ((vec / np.sqrt(values[:, None, :])) @ _adj(vec)) @ _adj(u)
    vh = _hartree(model, u)
    _check_herm(vh, "Hartree")
    bare = model.energies[:, :, None] * eye - model.vxc + vh
    return Update(
        _herm(mu * eye + root @ (bare + sx + sc - mu * eye) @ root),
        root @ root,
        sx,
        sc,
        vh,
        float(mu),
    )


@dataclass(frozen=True)
class FixedPoint:
    h: np.ndarray
    result: Update
    residuals: tuple


def solve(
    model, *, nodes=32, tol=1e-8, maxiter=80, mix=0.65, batch=True, history_size=6
):
    """Iterate the entire matrix in a fixed gauge, checking unmixed residuals."""
    if not (0 < mix <= 1 and 0 < tol < 1):
        raise ValueError("invalid mixing or tolerance")
    h = model.energies[:, :, None] * np.eye(model.energies.shape[1])
    if type(history_size) is not int or history_size < 1:
        raise ValueError("invalid history_size")
    history = []
    trials = []
    residuals = []
    for _ in range(maxiter):
        step = update(model, h, nodes=nodes, batch=batch)
        delta = step.h - h
        err = float(np.max(la.norm(delta, axis=(1, 2))))
        history.append(err)
        if err < tol:
            return FixedPoint(h, step, tuple(history))
        # Minimize the *unmixed* Hermitian residual over the affine
        # history. Solve for real coefficients without squaring conditioning.
        trials.append(h + mix * delta)
        residuals.append(
            np.ascontiguousarray(delta, dtype=np.complex128).view(float).ravel()
        )
        if len(trials) > history_size:
            trials.pop(0)
            residuals.pop(0)
        h = trials[-1]
        if len(trials) > 1:
            basis = np.stack(residuals[:-1]) - residuals[-1]
            weights = la.lstsq(basis.T, -residuals[-1], lapack_driver="gelsy")[0]
            h = _herm(h + np.tensordot(weights, np.stack(trials[:-1]) - h, axes=1))
    raise ArithmeticError(f"unconverged LQSGW fixed point {history[-3:]}")


@dataclass(frozen=True)
class Optical:
    """Static singlet TDA. The trace average includes spin and k normalization."""

    omega: np.ndarray
    strength: np.ndarray
    h: np.ndarray
    source: np.ndarray
    residual: float

    @property
    def moment(self):
        return 2 * self.omega @ self.strength


def optical(model, h, *, bse=True, max_bytes=2**31):
    """Rebuild W(q,0) from the input matrix for the direct kernel.

    The exchange leg excludes the macroscopic head. The direct kernel
    includes the same spherical head as GW. Only singlet TDA, no dW/dG.
    """
    if h.shape != model.vxc.shape:
        raise ValueError("mismatched band spaces")
    _check_herm(h, "optical Hamiltonian")
    e, u = np.linalg.eigh(h)
    nk, nb = e.shape
    o = model.nocc
    if e[:, o].min() <= e[:, o - 1].max():
        raise ValueError("gap closed")
    size = (nb - o) * o
    if 16 * 6 * (nk * size) ** 2 > max_bytes:
        raise MemoryError("dense BSE budget exceeded")
    d = _dipole(model, u)
    src = d[:, o:, :o].reshape(nk * size, 3) * np.sqrt(2 / (3 * nk))
    de = (e[:, o:, None] - e[:, None, :o]).ravel()
    mat = np.diag(de.astype(complex))
    if not bse:
        return Optical(de, np.sum(abs(src) ** 2, axis=1), mat, src, 0.0)
    for q in model.transfers:
        t = _rotate(q, u)
        inv = _dielectric(model, q, t, e, d, np.array([0j]), batch=True)[0]
        if q.head is not None:
            v = t[:, o:, :o].reshape(len(de), -1).copy()
            v[:, q.head] = 0
            mat += 2 * v @ _adj(v)
        w = np.einsum(
            "kacg,gh,kbvh->kabcv", t[:, o:, o:], inv, t[:, :o, :o].conj(), optimize=True
        )
        mat.reshape(nk, size, nk, size)[q.partner, :, np.arange(nk), :] -= w.reshape(
            nk, size, size
        )
    _check_herm(mat, "BSE kernel")
    vals, vec = la.eigh(mat, driver="evd")
    if vals[0] <= 0:
        raise ArithmeticError("unstable BSE")
    strength = np.sum(abs(_adj(vec) @ src) ** 2, axis=1)
    err = float(np.max(la.norm(mat @ vec - vec * vals, axis=0)))
    return Optical(vals, strength, mat, src, err)
