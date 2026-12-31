"""Coupled static-exchange ionic channels in a common S-orthonormal basis."""

from inspect import signature

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from atomx.constants import C_SQ, C
from atomx.numerics.shooting.dirac_coulomb import dirac_coulomb_outgoing


def boundary(t, k, z, r):
    """cQ/P - k/(2R) for outgoing and evanescent Dirac-Coulomb waves.

    The deep closed sector uses the decaying inverse-radius series only
    where converged. No continuation through an unresolved threshold.
    """
    if (
        not np.isfinite([t, k, z, r]).all()
        or not -C_SQ < t < C_SQ / 2
        or t == 0
        or not k
        or int(k) != k
        or r <= 0
        or abs(z) >= abs(k) * C
    ):
        raise ValueError("invalid Coulomb boundary")
    if t > 0:
        p, q = dirac_coulomb_outgoing(t, k, z, r)
        return C * q / p - k / (2 * r)
    lam = np.sqrt(-t * (2 + t / C_SQ))
    eta = z * (1 + t / C_SQ) / lam
    a = A = 1.0
    b = B = 0.0
    for i in range(1, 100):
        b = -((i - 1 - 2 * eta) * b + (-k - z / lam) * a) / (2 * lam * r)
        a = -(-k + z / lam) * b / i
        A += a
        B += b
        if abs(a) + abs(b) < 1e-15 * abs(A + B):
            return lam / (2 + t / C_SQ) * (B - A) / (A + B) - k / (2 * r)
    raise ArithmeticError("closed Coulomb tail unresolved")


def _product(a, b):
    """Real operator times complex columns, without promoting the large matrix."""
    x = np.ascontiguousarray(b, dtype=np.complex128)
    return (a @ x.view(np.float64)).view(np.complex128)


def response(block, thresholds, rotation, source, pairs, changes, *, charge=2):
    """Solve a whole angular block with two removed-electron fields per pair.

    'block' is the spectral factorization of a common radial field on
    the occupied complement. changes[a] + changes[b] is the difference
    between the actual channel Hamiltonian and this reference. Energies
    and widths are in Hartree. Positive and negative roots propagate.
    Subtract the regular interior sea in the common field only, retaining
    its surface and mixed terms. No target polarization is included.
    """
    t = np.asarray(thresholds)
    u = np.asarray(rotation)
    v = block.vectors
    e = block.energies
    w = block.surface
    r = block.radius
    m = t.size
    if (
        not m
        or t.ndim != 1
        or u.shape != (m, m)
        or source.shape != (len(v), m)
        or len(pairs) != m
        or any(len(pair) != 2 for pair in pairs)
        or not all(np.isrealobj(x) and np.all(np.isfinite(x)) for x in [u, t, source])
        or np.max(abs(u.T @ u - np.eye(m))) >= 1e-9
        or not (
            0 <= block.gram < 1e-7
            and 0 <= block.overlap < 1e-8
            and 0 <= block.backward_error < 1e-9
        )
    ):
        raise ValueError("mismatched ionic inputs")
    ids = {}
    for shell in dict.fromkeys(p for pair in pairs for p in pair):
        a = changes[shell]
        if a.shape != (len(v), len(v)) or not np.isrealobj(a):
            raise ValueError("mismatched field")
        ix = np.array([i for i, pair in enumerate(pairs) if shell in pair])
        ids[shell] = ix, np.array([pairs[i].count(shell) for i in ix])
    f = np.array([boundary(x, block.kappa, charge, r) for x in t])
    gap = e[:, None] - t
    cols = np.arange(m)
    p = np.argmin(abs(gap), axis=0)
    g = gap[p, cols]
    gap[p, cols] = np.inf
    if np.any(gap == 0) or np.any(e[p] < -1.5 * C_SQ):
        raise ArithmeticError("ambiguous radial poles")
    inv = 1 / gap
    z = 1 - f * ((w * w) @ inv)
    den = g * z - f * w[p] ** 2
    if np.any(abs(den) < 1e-14):
        raise ArithmeticError("unresolved bound pole")

    def green(a):
        b = w @ (inv * a)
        trace = (g * b + w[p] * a[p, cols]) / den
        x = inv * (a + w[:, None] * (f * trace))
        x[p, cols] = (z * a[p, cols] + f * w[p] * b) / den
        return x

    def apply(flat):
        y = flat.reshape(len(e), m)
        # Each term acts in the unrotated pair basis. Transform back
        # before the diagonal exterior match in target eigenchannels.
        psi = _product(v, y @ u.T)
        d = np.zeros_like(psi)
        for shell, (ix, counts) in ids.items():
            d[:, ix] += _product(changes[shell], psi[:, ix]) * counts
        return (y + green(_product(v.T, d) @ u)).ravel()

    a = (v.T @ source) @ u
    b = green(a)
    sea = e < -1.5 * C_SQ
    subtraction = np.sum(inv[sea] * a[sea] ** 2)

    def observe(x):
        value = np.sum(a * x) - subtraction
        width = 2 * f.imag @ abs(w @ x) ** 2
        error = abs(2 * value.imag - width)
        if not (width >= 0 and error < 1e-8 and np.isfinite(value)):
            raise ArithmeticError("flux mismatch")
        return [float(value.real), float(width), float(error)]

    history = []
    op = LinearOperator((b.size, b.size), matvec=apply, dtype=complex)
    x, status = gmres(
        op,
        b.ravel(),
        x0=b.ravel(),
        **{"rtol" if "rtol" in signature(gmres).parameters else "tol": 2e-10},
        atol=0.0,
        restart=40,
        maxiter=4,
        callback=history.append,
        callback_type="pr_norm",
    )
    residual = np.linalg.norm(apply(x) - b.ravel()) / max(np.linalg.norm(b), 1e-30)
    if status != 0 or not residual < 3e-10:
        raise ArithmeticError(f"ionic iteration {residual=} {status=}")
    return dict(
        common=observe(b),
        actual=observe(x.reshape(b.shape)),
        relative=float(residual),
        steps=len(history),
        sea=float(subtraction),
    )
