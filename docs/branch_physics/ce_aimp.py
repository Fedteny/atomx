"""Independent frozen O²⁻ ions beyond the quantum CeO8 fragment (atomic units).

Use a spherically averaged host Madelung potential for the ion. Keep the
exact short-range Hartree penetration of its spherical Gaussian density,
a spectral exchange representation on the ion's primitive span, and the
occupied -2 eps projection of Phys. Rev. B 53, 1138 (1996), Eqs. 3–4.
This additive frozen-ion approximation does not enforce exact inter-ion
orthogonality. Static induced dipoles still describe the external response.
"""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import erfc

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import ce_bath, ce_environment, ce_ground, ce_host

OXYGEN = ("cc-pvdz", "aug-cc-pvdz", "cc-pvtz")


def average(atom, matrix):
    """SO(3) scalar part, retaining radial cross terms in real spherical AOs."""
    if atom.natm != 1 or atom.cart or matrix.shape != (atom.nao, atom.nao):
        raise ValueError("one spherical center required")
    loc = atom.ao_loc_nr()
    out = np.zeros_like(matrix)
    for ell in set(atom.bas_angular(i) for i in range(atom.nbas)):
        m = 2 * ell + 1
        ids = [
            i
            for j in range(atom.nbas)
            if atom.bas_angular(j) == ell
            for i in range(loc[j], loc[j + 1], m)
        ]
        for i in ids:
            for j in ids:
                out[i : i + m, j : j + m] = np.eye(m) * (
                    np.trace(matrix[i : i + m, j : j + m]) / m
                )
    return out


def ion(shape, basis):
    """Closed shell of the *host*, with the central oxygen monopole removed."""
    from pyscf import gto, scf

    if basis not in OXYGEN:
        raise ValueError("unregistered exterior basis")
    cell, sites, q = shape[:3]
    center = sites[np.flatnonzero(q == -2)[0]]
    origin = (sites - center + cell / 2) % cell - cell / 2
    field = ewald([cell] * 3, origin, q, np.zeros((1, 3)), *ce_environment._EWALD)
    o = gto.M(atom="O 0 0 0", charge=-2, basis=basis, verbose=0)
    mf = scf.RHF(o)
    core = mf.get_hcore() - average(o, field.potential_matrix(o))
    mf.get_hcore = lambda *args: core
    mf.chkfile = None
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.kernel()
    p = mf.mo_coeff[:, :5]
    d = mf.make_rdm1()
    eps = mf.mo_energy[:5]
    norm = np.linalg.norm(mf.mo_coeff[:, 5:].T @ mf.get_fock() @ p)
    if not (
        mf.converged
        and eps[-1] < 0
        and mf.mo_energy[5] > eps[-1]
        and np.array_equal(mf.mo_occ[:5], np.full(5, 2))
        and norm < 1e-9
        and np.linalg.norm(d - average(o, d)) < 1e-9
    ):
        raise ArithmeticError("unbound or nonspherical exterior shell")
    primitive, transform = o.decontract_basis(aggregate=True)
    u = transform @ p
    s = primitive.intor_symmetric("int1e_ovlp")
    if not np.linalg.norm(u.T @ s @ u - np.eye(5)) < 1e-10:
        raise ArithmeticError("primitive contraction")
    # The closed-shell exchange operator uses a *one-spin* density.
    k = scf.hf.get_jk(primitive, u @ u.T, with_j=False)[1]
    left = solve(s, k, assume_a="pos")
    kernel = solve(s, left.T, assume_a="pos")
    residual = np.linalg.norm(s @ kernel @ s - k)
    if not residual < 1e-10:
        raise ArithmeticError("spectral exchange")
    penalty = (u * (-2 * eps)) @ u.T
    info = dict(
        basis=basis,
        gradient_Ha=float(norm),
        spherical_error=float(np.linalg.norm(d - average(o, d))),
        energy_with_field_Ha=float(mf.e_tot),
        orbital_Ha=eps.tolist(),
        metric_condition=float(np.linalg.cond(s)),
        exchange_error_Ha=float(residual),
        madelung_Ha=float(field.at(np.zeros((1, 3)))[0]),
        primitive_sha256=hashlib.sha256(
            json.dumps(primitive._basis, sort_keys=True).encode()
        ).hexdigest(),
    )
    return primitive, 2 * u @ u.T, kernel, penalty, info


def gaussians(atom, density):
    """Signed electron numbers in normalized s and spherical p products."""
    s = atom.intor_symmetric("int1e_ovlp")
    loc = atom.ao_loc_nr()
    data = []
    captured = np.zeros_like(s)
    for i in range(atom.nbas):
        ell = atom.bas_angular(i)
        if atom.bas_nprim(i) != 1 or atom.bas_nctr(i) != 1:
            raise ValueError("use primitive shells")
        if ell > 1:
            continue
        for j in range(i + 1):
            if atom.bas_angular(j) != ell:
                continue
            block = np.s_[loc[i] : loc[i + 1], loc[j] : loc[j + 1]]
            v = density[block]
            captured[block] = v
            captured.T[block] = v.T
            w = float(np.sum(v * s[block])) * (1 if i == j else 2)
            data.append((ell, atom.bas_exp(i)[0] + atom.bas_exp(j)[0], w))
    if not (
        np.linalg.norm(density - average(atom, density)) < 1e-9
        and np.linalg.norm(density - captured) < 1e-9
        and abs(sum(t[2] for t in data) - 10) < 1e-10
    ):
        raise ValueError("expected spherical 1s2 2s2 2p6 density")
    return np.array(data).T


def penetration(mol, points, weights, data):
    """J[O electrons] - 10/r for an active electron. Nuclear sign is opposite."""
    from pyscf import df, gto, lib

    ell, z, w = data
    out = np.zeros(mol.nao * (mol.nao + 1) // 2)
    for p, m in zip(points, weights, strict=True):
        pos = np.repeat(p[None], len(z), axis=0)
        q = gto.fakemol_for_charges(pos, expnt=z)
        eri = df.incore.aux_e2(mol, q, intor="int3c2e_sph", aosym="s2ij")
        out += m * (eri @ w)
        del eri
        # A normalized r² exp(-z r²) radial source has potential
        # erf(sqrt(z) r)/r minus 2 pi/(3z) times the normalized Gaussian.
        part = ell == 1
        q = gto.fakemol_for_charges(pos[part], expnt=z[part])
        local = df.incore.aux_e2(mol, q, intor="int3c1e_sph", aosym="s2ij")
        out -= m * (local @ (w[part] * (2 * np.pi / 3) / z[part]))
        del local
    v = mol.intor("int1e_grids", hermi=1, grids=points)
    short = lib.unpack_tril(out) - 10 * np.einsum("k,kij->ij", weights, v)
    r = cdist(mol.atom_coords(), points)
    if not np.all(r > 0):
        raise ValueError("coincident oxygen")
    phi = erfc(r[..., None] * np.sqrt(z)) @ w / r
    phi += np.exp(-(r[..., None] ** 2) * z) @ (ell * w * 2 * np.sqrt(z / np.pi) / 3)
    return short, float(mol.atom_charges() @ phi @ weights)


def centers(shape, count):
    cell, sites, q, old = shape[:4]
    xyz = ce_bath._centers(cell, sites, q, old[:8], 0.75)
    r = np.linalg.norm(xyz, axis=1)
    if type(count) is not int or not 0 < count <= len(xyz):
        raise ValueError("bad exterior size")
    order = np.argsort(r)
    if count < len(r) and r[order[count]] - r[order[count - 1]] < 1e-8:
        raise ValueError("split exterior shell")
    return xyz[order[:count]]


def terms(mol, shape, basis="cc-pvdz", count=32, *, reduce=True):
    """Add no monopoles. Only short-range corrections at existing bath sites."""
    from pyscf import gto

    start = perf_counter()
    if not np.allclose(
        mol.atom_coords(),
        ce_environment._oxygen_sites(shape[4][:8]),
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError("unmatched quantum cage")
    points = centers(shape, count)
    ids, mult = ce_ground._orbits(points)
    if not reduce:
        ids, mult = np.arange(count), np.ones(count, int)
    atom, d, k, b, report = ion(shape, basis)
    t = perf_counter()
    direct, enuc = penetration(mol, points[ids], mult, gaussians(atom, d))
    exchange = np.zeros_like(direct)
    pauli = np.zeros_like(direct)
    for i, m in zip(ids, mult, strict=True):
        moved = atom.set_geom_(points[i : i + 1], unit="Bohr", inplace=False)
        v = gto.intor_cross("int1e_ovlp", mol, moved)
        exchange -= m * (v @ k @ v.T)
        pauli += m * (v @ b @ v.T)
    ops = np.stack((direct, exchange, pauli))
    c, sc, g = ce_ground._basis(mol)
    if reduce:
        projected = c.T @ ops @ c
        projected[:, g[:, None] != g] = 0
        ops = sc @ projected @ sc.T
    ops = (ops + ops.transpose(0, 2, 1)) * 0.5
    if not np.isfinite(ops).all() or not np.isfinite(enuc):
        raise ArithmeticError("nonfinite frozen-ion operator")
    report.update(
        count=count,
        orbits=len(ids),
        outer_radius_A=float(np.max(np.linalg.norm(points, axis=1)) * ce_host.ANGSTROM),
        nearest_O_A=float(cdist(points, shape[4][:8]).min() * ce_host.ANGSTROM),
        ion_s=t - start,
        frobenius_orthonormal_Ha=np.linalg.norm(c.T @ ops @ c, axis=(1, 2)).tolist(),
        wall_s=perf_counter() - start,
        nuclear_Ha=enuc,
    )
    return ops, enuc, report
