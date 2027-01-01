"""Length-gauge optical vertex of the stationary closed-shell YAG host.

The two directions of a unit +mu perturbation exp(-i omega t) have
one-spin VO and OV amplitudes X=z+m and Y=z-m (both stored as ia).
With D the bare gap, J=(ia|jb), K=(ij|ab), L=(ib|ja), the equations are

    (D+4J-K-L) z - w m - F.T p = -mu
    (D-K+L) m - w z = 0
    (A-w^2 M) p - 4 F z = -u

F is the field of a negative pair. u repeats the applied direction on
every polarizable site. Reference dipoles already enter D. The last
equation follows from the same quadratic bath energy with driving +u.p.
Only the *variation* of the stationary RF enters the induced vertex.
The photon drives the host and the outer bath exactly once each.

This is TDHF consistent with the host DF exchange and induced dipoles.
The fixed scalar attachment frame, static frozen-ion operators and
diagonal atomic GW are not varied. No conserving GW vertex is implied.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.linalg.lapack import dpotri

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_modes, ce_yag


def inverse_mass(cell):
    """Reuse the exterior electronic oscillator of ce_modes.exterior.

    The unperturbed unit cell here belongs to the specimen. The Sellmeier
    pole from Zelmon et al., doi:10.1364/AO.37.004933, is a model.
    """
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError("invalid lattice")
    amp = ce_yag.EPS_ELECTRONIC - 1
    alpha = 3 * cell**3 / (4 * np.pi * 96) * amp / (amp + 3)
    return alpha * (1e4 / HARTREE_CM1) ** 2 * (1 + amp / 3) / 0.01185


class Sector:
    """All ia coordinates of a D2 irrep in contiguous occupied-irrep slabs."""

    def __init__(self, labels, gaps, k):
        no, nv = gaps.shape
        if not (
            labels.shape == (no + nv,)
            and np.issubdtype(labels.dtype, np.integer)
            and np.all((labels >= 0) & (labels < 4))
            and k in range(4)
        ):
            raise ValueError("invalid irreps")
        self.k = k
        self.occ = [np.flatnonzero(labels[:no] == a) for a in range(4)]
        self.vir = [np.flatnonzero(labels[no:] == a ^ k) for a in range(4)]
        self.slices = []
        pairs = []
        pos = 0
        for i, v in zip(self.occ, self.vir, strict=True):
            pairs.append((i[:, None] * nv + v).ravel())
            end = pos + len(pairs[-1])
            self.slices.append(slice(pos, end))
            pos = end
        self.indices = np.concatenate(pairs)
        self.gap = gaps.ravel()[self.indices]
        if pos == 0:
            raise ValueError("empty sector")

    def columns(self, a):
        return a.reshape(len(a), -1)[:, self.indices]


def axes(lines, dipole):
    """Verify pure non-scalar optical sources instead of assuming axis order."""
    if dipole.ndim != 3 or len(dipole) != 3 or not np.all(np.isfinite(dipole)):
        raise ValueError("invalid optical drive")
    norm = np.array([np.linalg.norm(line.columns(dipole), axis=1) for line in lines])
    ids = np.argmax(norm, axis=0)
    norm[ids, np.arange(3)] = 0
    if sorted(ids.tolist()) != [1, 2, 3] or np.linalg.norm(norm) > 1e-8:
        raise ValueError("dipoles do not resolve three pure D2 axes")
    return ids.tolist()


def blocks(line, lines, direct, oo, vv):
    """Bare electronic Hessians before elimination of induced dipoles.

    Only the direct irreps that couple to light need a solve. The scalar
    irrep is still mandatory for the crossed integral (ib|ja).
    """
    k = line.k
    plus = 4 * direct[k]
    minus = np.empty_like(plus)
    for a in range(4):
        for b in range(a + 1):
            i, j = line.occ[a], line.occ[b]
            u, v = line.vir[a], line.vir[b]
            if not len(i) * len(j) * len(u) * len(v):
                continue
            ij = oo[:, i[:, None], j].reshape(len(oo), -1)
            ab = vv[:, u[:, None], v].reshape(len(vv), -1)
            kernel = (
                (ij.T @ ab)
                .reshape(len(i), len(j), len(u), len(v))
                .transpose(0, 2, 1, 3)
            )
            g = k ^ a ^ b
            sector = lines[g]
            crossed = (
                direct[g][sector.slices[a], sector.slices[b]]
                .reshape(len(i), len(v), len(j), len(u))
                .transpose(0, 3, 2, 1)
            )
            sl, sr = line.slices[a], line.slices[b]
            p = plus[sl, sr].reshape(kernel.shape)
            m = minus[sl, sr].reshape(kernel.shape)
            p -= kernel
            p -= crossed
            np.subtract(crossed, kernel, out=m)
            if a != b:
                plus[sr, sl] = plus[sl, sr].T
                minus[sr, sl] = minus[sl, sr].T
    for v in (plus, minus):
        v.flat[:: len(v) + 1] += line.gap
    return plus, minus


def _chol(a):
    if a.shape[0] != a.shape[1] or not (
        np.all(np.isfinite(a)) and np.max(abs(a - a.T)) < 1e-10
    ):
        raise ValueError("require finite symmetric Hessian")
    try:
        return cholesky(a, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("unstable or above first pole") from exc


def inverse(minus):
    z, info = dpotri(_chol(minus), lower=True, overwrite_c=True)
    if info:
        raise ArithmeticError(f"minus inverse {info}")
    z = np.tril(z)
    return z + np.tril(z, -1).T


def solve(plus, inv_minus, fo, drive, u, bath, w, inv_mass):
    """Both electronic and environment sources. No broadening or pole shift."""
    if not (np.isfinite(w) and inv_mass > 0 and np.isfinite(inv_mass)):
        raise ValueError("invalid frequency or bath mass")
    a = bath.copy()
    a.flat[:: len(a) + 1] -= w * w / inv_mass
    l = _chol(a)
    r = solve_triangular(l, fo, lower=True)
    s = solve_triangular(l, u, lower=True)
    pencil = plus - w * w * inv_minus
    pencil -= 4 * (r.T @ r)
    f = _chol(pencil)
    z = -cho_solve((f, True), drive + r.T @ s)
    m = w * (inv_minus @ z)
    external = -cho_solve((l, True), u)
    p = external + 4 * cho_solve((l, True), fo @ z)
    return z, m, p, external


def contract(data, z, m):
    """Independently apply unprojected dF to both hands and active legs.

    For a spatial one-spin dP the derivative is 2J[dP]-K[dP]. dP is
    nonsymmetric at finite frequency. Do not average its time orders.
    """
    oo, ov, vv = (data[k] for k in ("oo", "ov", "vv"))
    active = data["active"]
    x, y = z + m, z - m
    iq = np.zeros_like(z)
    qi = np.zeros_like(z)
    h = np.zeros((len(active), len(active)))
    k = np.zeros_like(h)
    for i in range(0, len(oo), 12):
        sl = slice(i, i + 12)
        b, r, v = oo[sl], ov[sl], vv[sl]
        wt = 4 * (r.reshape(len(r), -1) @ z.ravel())
        field = np.einsum("p,pij->ij", wt, r)
        # (ai) transposed and (ia), including their crossed exchange.
        iq += field - (b @ x @ v + r @ y.T @ r).sum(axis=0)
        qi += field - (b @ y @ v + r @ x.T @ r).sum(axis=0)
        aa = active @ v
        ai = active @ r.transpose(0, 2, 1)
        h += np.einsum("p,pij->ij", wt, aa) @ active.T
        k -= (aa @ x.T @ ai.transpose(0, 2, 1) + ai @ y @ aa.transpose(0, 2, 1)).sum(
            axis=0
        )
    return iq, qi, h, k


def check(data, axis, w, z, m, p, external):
    """Full-space residual, host polarization and signed E1 matrices."""
    iq, qi, h, k = contract(data, z, m)
    f = data["fo"].reshape(len(p), -1)
    gaps = data["gaps"]
    d = data["dipole"][axis]
    u = np.tile(ce_modes._AXES[axis], len(p) // 3)
    pot = (p @ f).reshape(gaps.shape)
    a = data["hessian"]
    pole = w * w / inverse_mass(float(data["cell"]))
    residual = [
        np.linalg.norm((gaps - w) * (z + m) + d + iq - pot),
        np.linalg.norm((gaps + w) * (z - m) + d + qi - pot),
        np.linalg.norm(a @ p - pole * p - 4 * (f @ z.ravel()) + u),
        np.linalg.norm(a @ external - pole * external + u),
    ]
    if not max(residual) < 1e-8 or not np.all(np.isfinite(residual)):
        raise ArithmeticError(f"full driven residuals {residual}")
    ft = data["ft"]
    induced = -np.einsum("p,pij->ij", p, ft)
    classical = -np.einsum("p,pij->ij", external, ft)
    tensors = np.stack([data["bare"][axis], classical, h, k, induced - classical])
    chi = 4 * np.einsum("xia,ia->x", data["dipole"], z) + ce_modes._AXES @ p.reshape(
        -1, 3
    ).sum(axis=0)
    if not (
        chi[axis] < 0
        and max(abs(np.delete(chi, axis))) < 1e-7
        and np.all(np.isfinite(tensors))
    ):
        raise ArithmeticError("inconsistent dipole susceptibility")
    if w == 0 and np.linalg.norm(k - k.T) > 1e-10:
        raise ArithmeticError("static exchange asymmetry")
    return tensors, dict(
        residual=residual,
        polarizability_au=float(-chi[axis]),
        x_norm=float(np.linalg.norm(z + m)),
        y_norm=float(np.linalg.norm(z - m)),
        exchange_skew=float(np.linalg.norm(k - k.T)),
    )
