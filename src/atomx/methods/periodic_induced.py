"""Finite-transfer induced screening in a periodic singlet optical subspace.

The added term is -Tr[W dP W dP]/2 only. The fixed-W parent is a static
TDA kernel, not the frozen part of a full dynamical conserving kernel.
See docs/gw_feedback/feedback.md. Hartree atomic units throughout.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

from atomx.methods import periodic_feedback as pf
from atomx.methods import periodic_gw as gw


def _adj(a):
    return a.conj().swapaxes(-1, -2)


def _connection_variation(model, links, u, x):
    """Coefficients of X and X* in the interband optical length.

    x[k] is a singlet orbital rotation normalized per spin. Differentiate
    both ends and the occupied dual itself, including its inverse overlap.
    """
    if links.model is not model:
        raise ValueError("mismatched projection")
    o = model.nocc
    v, c = u[:, :, :o], u[:, :, o:]
    near = links.overlap @ v[links.partner]
    inv = np.linalg.inv(_adj(v) @ near)
    f = (_adj(c) @ near) @ inv
    # For dV=C X, dC†=-X V†, dV†=X† C†.
    move = (links.overlap @ c[links.partner]) @ x[links.partner]
    plus = ((_adj(c) - f @ _adj(v)) @ move) @ inv - x
    minus = -f @ _adj(x) @ f

    def contract(a):
        return 1j * np.einsum("ekcv,ex->kcvx", a, links.weights, optimize=True)

    k = links.correction
    change = np.einsum(
        "kac,kabx,kbv->kcvx", c.conj(), k, c @ x, optimize=True
    ) - np.einsum("kac,kabx,kbv->kcvx", (v @ _adj(x)).conj(), k, v, optimize=True)
    return contract(plus) + change, contract(minus)


def _transition(a, o):
    return np.concatenate(
        (a[:, o:, :o].reshape(-1, *a.shape[3:]), a[:, :o, o:].reshape(-1, *a.shape[3:]))
    )


def _legs(model, q, u, d, rotations, links, axis=None):
    """Return r, d_X r and d_X* r for both signed time orders."""
    o = model.nocc
    p = q.partner
    t = gw._rotate(q, u)
    a, b = [], []
    for x in rotations:
        # The perturbation on each spin is X/sqrt(2).
        tx = np.zeros_like(u)
        tx[:, o:, :o] = x / np.sqrt(2.0)

        def commutator(y):
            return np.einsum("kijg,kjl->kilg", t, y, optimize=True) - np.einsum(
                "kij,kjlg->kilg", y[p], t, optimize=True
            )

        a.append(_transition(commutator(tx), o))
        b.append(_transition(commutator(-_adj(tx)), o))
    r = _transition(t, o)
    if q.head is not None:
        if axis not in (0, 1, 2):
            raise ValueError("head needs a Cartesian direction")
        scale = 1j * np.sqrt(4 * np.pi / (model.volume * len(u)))
        r[:, q.head] = scale * _transition(d[..., axis], o)
        for j, x in enumerate(rotations):
            h, k = _connection_variation(model, links, u, x / np.sqrt(2.0))
            a[j][:, q.head] = (
                scale * np.r_[h[..., axis].ravel(), _adj(k[..., axis]).ravel()]
            )
            b[j][:, q.head] = (
                scale * np.r_[k[..., axis].ravel(), _adj(h[..., axis]).ravel()]
            )
    return np.sqrt(2.0) * r, np.sqrt(2.0) * np.stack(a), np.sqrt(2.0) * np.stack(b)


def _modes(r, gap):
    """All poles of the signed, complex dRPA resolvent on a q block."""
    j = np.sign(gap)
    h = r @ _adj(r)
    h.flat[:: len(j) + 1] += abs(gap)
    root = la.cholesky(h, lower=True, overwrite_a=True)
    w, v = la.eigh((_adj(root) * j) @ root, driver="evd")
    u = la.solve_triangular(_adj(root), v) * np.sqrt(abs(w))
    if np.sum(w > 0) != np.sum(j > 0) or np.min(abs(w)) < 1e-12:
        raise ArithmeticError("unstable screening modes")
    return w, u


def _gram(a):
    m = a.reshape(len(a), -1)
    return m.conj() @ m.T


@dataclass(frozen=True)
class Induced:
    """Finite-frequency increment to the TDA inverse on chosen directions."""

    contact: np.ndarray
    kernel: np.ndarray
    frequencies: np.ndarray
    threshold: float
    poles: int


def _sector(r, a, b, gap, z, fold):
    """Woodbury expansion of the two screened bubble derivatives.

    R = [diag(|gap|) + r r† - w J]^-1 up to an overall minus.
    The two single-leg terms with a bare line are subtractions, including
    both time orders. The contact is required by the same identity.
    """
    w, u = _modes(r, gap)
    ra = _adj(u) @ r
    ua, ub = _adj(u) @ a, _adj(u) @ b
    c = (_gram(ua) - _gram(a) + (_gram(ub) - _gram(b)).T) / 4
    ans = np.broadcast_to(c, (len(z), *c.shape)).copy()
    threshold = np.inf
    count = 0
    for s in (1, -1):
        i, l = s * w > 0, s * w < 0
        p, t = s * gap > 0, s * gap < 0
        # Positive signed transfer first, then the conjugate time order.
        left = ua[:, i] @ _adj(ra[l])
        left += ra[i] @ _adj(ub[:, l])
        for sign, ep, em, amp in (
            (1, w[i], w[l], left),
            (-1, gap[p], w[l], a[:, p] @ _adj(ra[l])),
            (-1, w[i], gap[t], ra[i] @ _adj(b[:, t])),
        ):
            poles = s * (ep[:, None] - em).ravel()
            threshold = min(threshold, float(poles.min()))
            count += poles.size
            value = fold(poles, amp.reshape(len(c), -1), s * z)
            ans += (sign * 0.5) * value
    return Induced(c, ans, z, threshold, count)


def direct(poles, amp, z):
    """Direct Cauchy sum with bounded workspace. All poles are positive."""
    rows = amp.shape[0]
    out = np.zeros((len(z), rows, rows), complex)
    for start in range(0, len(poles), 4096):
        sl = slice(start, start + 4096)
        a = amp[:, sl]
        gram = (a.conj()[:, None] * a).reshape(rows * rows, -1)
        out += ((1 / (z[:, None] - poles[sl])) @ gram.T).reshape(out.shape)
    return out


def _pairs(transfers, paired):
    """Exchange the two density legs. This requires no time reversal of H."""
    if not paired:
        yield from ((t, 1) for t in transfers)
        return
    pending = {tuple(t.partner): t for t in transfers}
    if len(pending) != len(transfers):
        raise ValueError("duplicate transfer")
    for q in transfers:
        if pending.pop(tuple(q.partner), None) is None:
            continue
        back = tuple(np.argsort(q.partner))
        if back == tuple(q.partner):
            yield q, 1
            continue
        other = pending.pop(back)
        # The two integer lists differ by a translation and reversal.
        shift = q.fields.min(axis=0) + other.fields.max(axis=0)
        order = {tuple(g): i for i, g in enumerate(other.fields)}
        if len(q.fields) != len(other.fields) or not all(
            tuple(g) in order for g in shift - q.fields
        ):
            raise ValueError("incompatible reciprocal fields")
        perm = [order[tuple(g)] for g in shift - q.fields]
        check = other.vertex[q.partner][..., perm].conj().swapaxes(1, 2)
        if not np.allclose(check, q.vertex, atol=1e-12, rtol=0):
            raise ValueError("adjoint mismatch")
        yield q, 2


def kernel(
    model,
    h,
    *,
    links,
    rotations,
    frequencies,
    fold=direct,
    paired=True,
    max_bytes=2**31,
):
    """Integrate all transfer blocks, retaining the two signs of the bubble.

    rotations[axis,k,c,v] is in the ordered eigenvectors of h. No assumed
    inversion or time-reversal symmetry. The Gamma block is an average of
    directional Hessians of the optical limit.
    """
    z = np.asarray(frequencies, complex)
    if (
        z.ndim != 1
        or not len(z)
        or not np.isfinite(z).all()
        or np.any((z.imag == 0) & (z.real != 0))
    ):
        raise ValueError("nonreal frequencies or static zero required")
    nk, nb = model.energies.shape
    o = model.nocc
    x = np.asarray(rotations, complex)
    if (
        x.ndim != 4
        or not len(x)
        or x.shape[1:] != (nk, nb - o, o)
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid singlet rotations")
    nt = 2 * nk * o * (nb - o)
    estimate = 16 * (
        (10 + 2 * len(x)) * nt**2
        + max(q.vertex.shape[-1] for q in model.transfers) * nt * (10 + 8 * len(x))
        + len(z) * (4096 + 5 * len(x) ** 2)
    )
    if estimate > max_bytes:
        raise MemoryError(f"induced kernel needs about {estimate} bytes")
    gw._check_herm(h, "QP Hamiltonian")
    e, u = np.linalg.eigh(h)
    if e[:, o].min() <= e[:, o - 1].max():
        raise ValueError("gap closed")
    d = links.dipole(model, u)
    total = np.zeros((len(z), len(x), len(x)), complex)
    contact = np.zeros((len(x), len(x)), complex)
    threshold = np.inf
    count = 0
    for q, multiplicity in _pairs(model.transfers, paired):
        gap = _transition(e[q.partner, :, None] - e[:, None, :], o)
        axes = (0, 1, 2) if q.head is not None else (None,)
        for axis in axes:
            r, a, b = _legs(model, q, u, d, x, links, axis)
            term = _sector(r, a, b, gap, z, fold)
            total += multiplicity * term.kernel / len(axes)
            contact += multiplicity * term.contact / len(axes)
            count += multiplicity * term.poles
            threshold = min(threshold, term.threshold)
    return Induced(contact, total, z, threshold, count)


@dataclass(frozen=True)
class Optical:
    """Resummed polarizability in bohr³ and high-frequency moment per cell."""

    optical: gw.Optical
    induced: Induced
    alpha: np.ndarray
    fixed: np.ndarray
    static: np.ndarray
    moment: float
    residual: float


def response(model, h, *, links, z, fold=direct, paired=True, max_bytes=2**31):
    """Solve the projected finite-transfer response, keeping the full TDA parent.

    The kernel is projected on the three orthonormalized dipole columns only.
    The parent resolvent propagates through *all* singlet transitions. The
    projected Dyson equation is solved on each frequency, including -z.
    """
    z = np.asarray(z, dtype=complex)
    if z.ndim != 1 or not len(z) or np.any(z.imag <= 0) or not np.isfinite(z).all():
        raise ValueError("retarded probes required")
    opt = pf.optical(model, h, links=links, max_bytes=max_bytes)
    source = opt.source
    basis, coeff = la.polar(source)
    if np.linalg.eigvalsh(coeff)[0] < 1e-12:
        raise ValueError("need three independent optical directions")
    nk, nb = model.energies.shape
    o = model.nocc
    x = basis.T.reshape(3, nk, nb - o, o)
    probes = np.r_[z, -z, 0j]
    ind = kernel(
        model,
        h,
        links=links,
        rotations=x,
        frequencies=probes,
        fold=fold,
        paired=paired,
        max_bytes=max_bytes,
    )
    # Diagonalize rather than dropping the dark parent modes in the inverse.
    vals, v = la.eigh(opt.h, driver="evd")
    amp = _adj(v) @ basis
    r = np.einsum(
        "ia,fi,ib->fab", amp.conj(), 1 / (vals - probes[:, None]), amp, optimize=True
    )
    gw._check_herm(ind.contact, "induced contact")
    gw._check_herm(ind.kernel[-1], "static induced kernel")
    if np.linalg.eigvalsh(np.linalg.inv(r[-1]) + ind.kernel[-1])[0] <= 0:
        raise ArithmeticError("unstable static optical response")

    def solve(k):
        a = np.eye(3) + r @ k
        solution = np.linalg.solve(a, r)
        err = np.max(abs(a @ solution - r))
        if not err < 1e-8:
            raise ArithmeticError("projected response residual")
        t = np.trace(_adj(coeff) @ solution @ coeff, axis1=1, axis2=2)
        return t[: len(z)] + t[len(z) : -1], float(err)

    full, res = solve(ind.kernel)
    adiabatic, _ = solve(ind.kernel[-1])
    fixed, _ = solve(np.zeros((3, 3)))
    moment = opt.moment + 2 * np.trace(_adj(coeff) @ ind.contact @ coeff).real
    return Optical(opt, ind, full, fixed, adiabatic, float(moment), res)
