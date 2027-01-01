"""Singlet particle-hole modes coupled to the electronic YAG oscillator.

Use only for the CeO8 site and host definition of ce_host. Atomic units.
The Sellmeier extrapolation is a model of the exterior, not a measured UV
excitation. The electronic and oscillator blocks share one energy Hessian.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_bath, ce_host, ce_yag

_AXES = np.array([[1.0, 0, 0], [0, 2**-0.5, 2**-0.5], [0, -(2**-0.5), 2**-0.5]])


def canonical(mf):
    """Restore exact sectors inside near-degenerate HF multiplets.

    Reconstruct the *same* spectral Fock matrix. Check its generalized
    eigen-equation and occupation before using any symmetry labels.
    """
    import copy

    from pyscf import symm

    so, ir = symm.basis.symm_adapted_basis(mf.mol, "D2", coordinates=_AXES)
    s = mf.get_ovlp()
    u = s @ mf.mo_coeff
    f = (u * mf.mo_energy) @ u.T
    ee, cc, labels = [], [], []
    for x, label in zip(so, ir, strict=True):
        d, v = eigh(x.T @ f @ x, x.T @ s @ x)
        ee.extend(d)
        cc.extend((x @ v).T)
        labels.extend([label] * len(d))
    ix = np.argsort(ee)
    c = np.asarray(cc).T[:, ix]
    e = np.asarray(ee)[ix]
    err = np.linalg.norm(f @ c - (s @ c) * e)
    if (
        not err < 1e-9
        or not np.allclose(e, mf.mo_energy, atol=1e-10, rtol=0)
        or np.any(np.diff(mf.mo_occ) > 0)
    ):
        raise ValueError("D2 is not a symmetry of the occupied and virtual spectrum")
    result = copy.copy(mf)
    result.mo_coeff = c
    result.mo_energy = e
    return result, np.asarray(labels)[ix], float(err)


def _basis(points):
    """Orthonormal D2 basis of all vectors on the oxygen sites."""
    from pyscf.symm import param
    from scipy.spatial.distance import cdist

    mats = []
    for g in param.OPERATOR_TABLE["D2"]:
        matrix = _AXES.T @ param.D2H_OPS[g] @ _AXES
        d = cdist(points @ matrix.T, points)
        if np.max(d.min(axis=1)) > 1e-9:
            raise ValueError("incomplete exterior oxygen orbit")
        mats.append(np.kron((d < 1e-9).astype(float), matrix))
    # Each group orbit of a site has four members with a trivial stabilizer.
    left = np.ones(len(points), bool)
    seeds = []
    for i in range(len(points)):
        if left[i]:
            seeds.extend(range(3 * i, 3 * i + 3))
            for m in mats:
                left[np.argmax(abs(m[:, 3 * i])) // 3] = False
    result = []
    for _, *row in param.CHARACTER_TABLE["D2"]:
        result.append(
            sum(x * m[:, seeds] for x, m in zip(row, mats, strict=True)) * 0.5
        )
    u = np.hstack(result)
    if u.shape != mats[0].shape or np.max(abs(u.T @ u - np.eye(len(u)))) > 1e-10:
        raise ValueError("incomplete or non-free D2 vector representation")
    return u, np.repeat(np.arange(4), len(seeds))


def polarize(reference, radius, *, geometry=None):
    """Bind the static and dynamic exterior to the same stationary calculation."""
    host = ce_host.geometry(True)
    if geometry is None:
        geometry = host
    elif any(
        not np.array_equal(a, b) for a, b in zip(geometry[:4], host[:4], strict=True)
    ):
        raise ValueError("different parent lattice or outer site order")
    mf, bath, report = ce_bath.polarize(reference, geometry, radius)
    mf.ce_bath_coords = mf.mol.atom_coords().copy()
    mf.ce_bath_radius = radius
    return mf, bath, report


def exterior(mf, bath, radius, split):
    """Return mass-weighted oscillator stiffness and packed electronic field."""
    if bath is None:
        if radius is not None or getattr(mf, "ce_fixed_bath", False):
            raise ValueError("missing stationary field")
        return np.zeros((0, 0)), None, np.zeros(0, dtype=int), 0.0
    cell, s, q, old, _, _ = ce_host.geometry(True)
    if (
        radius is None
        or getattr(mf, "ce_bath_radius", None) != radius
        or not getattr(mf, "ce_fixed_bath", False)
        or not np.array_equal(mf.mol.atom_coords(), mf.ce_bath_coords)
    ):
        raise ValueError("requires the stationary YAG reference")
    pts = ce_bath._centers(cell, s, q, old[:8], radius)
    # Invert Clausius-Mossotti for the electronic Sellmeier term only.
    # 0.01185 um^2 from Zelmon et al. doi:10.1364/AO.37.004933.
    amp = ce_yag.EPS_ELECTRONIC - 1
    alpha = 3 * cell**3 / (4 * np.pi * 96) * amp / (amp + 3)
    freq = 1.0e4 / HARTREE_CM1 * np.sqrt((1 + amp / 3) / 0.01185)
    inv_mass = alpha * freq**2
    a = ce_bath._dipoles(pts, alpha)
    field = ce_bath._fields(mf.mol, pts)
    check = solve_triangular(cholesky(a, lower=True), field, lower=True)
    if check.shape != bath.shape or not np.allclose(check, bath, rtol=0, atol=1e-11):
        raise ValueError("stationary and dynamic oxygen fields differ")
    u, labels = _basis(pts) if split else (np.eye(len(a)), np.zeros(len(a), dtype=int))
    return (
        inv_mass * (u.T @ a @ u),
        np.sqrt(inv_mass) * (u.T @ field),
        labels,
        float(freq),
    )


def solve(plus, minus, coupling, stiffness):
    """Real P=X+Y, Q=X−Y and mass-weighted dipole coordinates.

    H- = L L.T, P=L Z/sqrt(w), Q=L^-T Z sqrt(w). The external
    mass-weighted coordinates augment Z. No rotating-wave approximation.
    """
    l = cholesky(minus, lower=True)
    n = len(l)
    h = np.empty((n + len(stiffness),) * 2, order="F")
    h[:n, :n] = l.T @ plus @ l
    h[n:, :n] = -2 * coupling @ l
    h[n:, n:] = stiffness
    sq, z = eigh(h, lower=True, driver="evd", overwrite_a=True, check_finite=False)
    if not np.isfinite(sq).all() or sq[0] <= 0:
        raise ArithmeticError("unstable coupled response")
    w = np.sqrt(sq)
    p = l @ z[:n] / np.sqrt(w)
    q = solve_triangular(l.T, z[:n]) * np.sqrt(w)
    mu = z[n:] / np.sqrt(w)
    # Check both unsquared electronic equations and the oscillator equation.
    first = plus @ p - 2 * coupling.T @ mu
    second = minus @ q
    err = max(
        np.max(np.linalg.norm(first - q * w, axis=0) / w),
        np.max(np.linalg.norm(second - p * w, axis=0) / w),
    )
    if len(stiffness):
        third = stiffness @ mu - 2 * coupling @ p
        err = max(err, np.max(np.linalg.norm(third - mu * sq, axis=0) / sq))
    norm = np.sum(p * q, axis=0) + np.sum(mu * mu, axis=0) * w
    if not (err < 1e-8 and np.max(abs(norm - 1)) < 1e-9):
        raise ArithmeticError("inconsistent coupled modes")
    return w, p, q, mu, float(err)
