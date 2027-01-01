"""Transfer a matched scalar RHF host increment onto the Ce IV spinors.

The gas and embedded references describe the Xe-like core. Their difference
acts on a single attached electron. The 12 real orbitals retain the gas
radial shapes apart from occupied-space exclusion. This is a scalar host
correction, with spin-orbit coupling supplied by the native free ion.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import block_diag, eigh

from atomx.numerics.bspline.evaluate import eval_P
from docs.branch_physics import ce


def _occupied(mf):
    from pyscf.scf import hf

    if (
        not isinstance(mf, hf.RHF)
        or isinstance(mf, hf.KohnShamDFT)
        or not mf.converged
        or mf.mol.cart
        or mf.mol.spin
        or mf.mol.atom_pure_symbol(0) != "Ce"
        or np.iscomplexobj(mf.mo_coeff)
        or np.ndim(mf.mo_coeff) != 2
        or not np.isin(mf.mo_occ, [0, 2]).all()
        or np.sum(mf.mo_occ) != mf.mol.nelectron
    ):
        raise ValueError("expected converged real spherical Ce-first RHF")
    s = mf.get_ovlp()
    occ = mf.mo_coeff[:, mf.mo_occ == 2]
    if not np.allclose(occ.T @ s @ occ, np.eye(occ.shape[1]), atol=1e-10, rtol=0):
        raise ValueError("occupied orbitals are not S-orthonormal")
    return s, occ


def _operators(mf):
    s, occ = _occupied(mf)
    j, k = mf.get_jk(dm=mf.make_rdm1())
    return s, occ, mf.get_hcore() + j, -0.5 * k


def _gas_shell(mol, s, occ, fock, ell):
    """Trace out the angular degeneracy before selecting a radial root."""
    from pyscf import gto

    n = 2 * ell + 1
    loc = mol.ao_loc_nr()
    idx, moments = [], []
    for b in range(mol.nbas):
        if mol.bas_angular(b) == ell:
            idx.extend(range(loc[b], loc[b + 1]))
            alpha = mol.bas_exp(b)
            # Use the same phase as the native large component, integral
            # of r P(r) dr positive, with P(r) = r R(r).
            weight = gto.gto_norm(ell, alpha) * gto.gaussian_int(ell + 2, alpha)
            moments.extend(weight @ mol.bas_ctr_coeff(b))
    if not idx:
        raise ValueError(f"missing gas basis for l={ell}")

    def radial(x):
        blocks = x[np.ix_(idx, idx)].reshape(len(moments), n, len(moments), n)
        return np.einsum("aibi->ab", blocks) / n

    energies, vectors = eigh(radial(fock), radial(s))
    occupied = np.trace(radial(occ @ occ.T @ s))
    root = round(occupied)
    if abs(occupied - root) > 1e-8 or (ell == 3 and root != 0) or root >= len(energies):
        raise ValueError(f"incomplete Ce core or no virtual shell for l={ell}")
    v = vectors[:, root]
    moment = moments @ v
    if not np.isfinite(moment) or abs(moment) < 1e-10:
        raise ValueError("indeterminate gas radial phase")
    c = np.zeros((mol.nao, n))
    c[idx] = np.kron(v[:, None], np.eye(n)) * np.sign(moment)
    e = energies[root]
    if np.max(abs((fock - e * s) @ c)) > 1e-8 or np.linalg.norm(occ.T @ s @ c) > 1e-6:
        raise ValueError("gas reference must have complete spherical Ce virtual shells")
    return c, float(e)


def _exclude(c, s, occ):
    """S-orthogonal projection followed by symmetric orthonormalization."""
    q = c - occ @ (occ.T @ s @ c)
    w, v = eigh(q.T @ s @ q)
    if w[0] <= 1e-10:
        raise ValueError("occupied projection loses the Ce active space")
    out = q @ ((v / np.sqrt(w)) @ v.T)
    residual = max(
        np.linalg.norm(out.T @ s @ out - np.eye(c.shape[1])),
        np.linalg.norm(occ.T @ s @ out),
    )
    if residual > 1e-10:
        raise ArithmeticError("invalid occupied-space exclusion")
    return out, float(w[0]), float(residual)


def project(gas, cluster):
    """Return gas and cluster active AOs, scalar host parts in Ha and checks.

    Each coefficient matrix has 12 columns in PySCF real spherical order
    (seven 4f followed by five 5d). The electrostatic and exchange terms
    compare Fock operators on identical Ce functions. The Pauli term is
    the change from excluding all occupied cluster orbitals. Individual
    terms depend on this partition, only the sum is the projected change.
    """
    g, c = gas.mol, cluster.mol
    if (
        g.natm != 1
        or g.charge != 4
        or not np.array_equal(g.atom_coord(0), c.atom_coord(0))
        or g._basis[g.atom_symbol(0)] != c._basis[c.atom_symbol(0)]
        or g._ecp.get(g.atom_symbol(0)) != c._ecp.get(c.atom_symbol(0))
    ):
        raise ValueError("expected matched Ce4+ center, basis and core")
    sg, og, hg, xg = _operators(gas)
    sc, oc, hc, xc = _operators(cluster)
    if not np.allclose(sc[: g.nao, : g.nao], sg, atol=1e-12, rtol=0):
        raise ValueError("different Ce AO metrics")
    f, ef = _gas_shell(g, sg, og, hg + xg, 3)
    d, ed = _gas_shell(g, sg, og, hg + xg, 2)
    cg, _, rg = _exclude(np.hstack([f, d]), sg, og)
    bare = np.pad(cg, ((0, c.nao - g.nao), (0, 0)))
    cc, retained, rc = _exclude(bare, sc, oc)
    parts = dict(
        electrostatic=bare.T @ hc @ bare - cg.T @ hg @ cg,
        exchange=bare.T @ xc @ bare - cg.T @ xg @ cg,
        pauli=cc.T @ (hc + xc) @ cc - bare.T @ (hc + xc) @ bare,
    )
    total = cc.T @ (hc + xc) @ cc - cg.T @ (hg + xg) @ cg
    error = float(np.max(abs(sum(parts.values()) - total)))
    if not np.isfinite(error) or error > 1e-10:
        raise ArithmeticError("inconsistent host partition")
    return (
        cg,
        cc,
        parts,
        dict(
            gas_4f_Ha=ef,
            gas_5d_Ha=ed,
            min_retained_norm2=retained,
            metric_residual=max(rg, rc),
            partition_residual_Ha=error,
        ),
    )


def _native(orbs, bsp):
    if set(orbs) != set(ce.KEYS):
        raise ValueError("expected all four Ce subshells")
    p = np.stack([eval_P(orbs[key][0], bsp).ravel() for key in ce.KEYS])
    r = bsp["gr"].ravel()
    w = bsp["grw"].ravel()
    moment = p @ (w * r)
    if (
        np.iscomplexobj(p)
        or not np.isfinite(moment).all()
        or np.min(abs(moment)) < 1e-10
    ):
        raise ValueError("indeterminate native radial phase")
    return r, w, p, np.sign(moment)


def radial_overlap(gas, cg, orbs, bsp):
    """Signed large-component overlaps on the native grid, in ce.KEYS order."""
    r, w, p, phase = _native(orbs, bsp)
    # On the positive z axis only the m=0 member of each shell survives.
    xyz = gas.mol.atom_coord(0) + np.outer(r, [0, 0, 1])
    z = gas.mol.eval_gto("GTOval_sph", xyz) @ cg[:, [3, 9]]
    radial = z * np.sqrt(4 * np.pi / np.array([7, 5])) * r[:, None]
    overlap = (p * np.repeat(radial.T, 2, axis=0)) @ w
    if not np.isfinite(overlap).all() or np.any(overlap * phase <= 0):
        raise ValueError("inconsistent gas and native radial phases")
    return overlap.tolist()


def lift(matrix, orbs, bsp):
    """Lift a spin-independent real operator to the native 24-state basis.

    PySCF orders j=l-1/2 before j=l+1/2 and m_j in ascending order, as
    in ce.SPIN. Radial signs are fixed separately for all four subshells.
    No rescaling by overlaps or second application of radial integrals.
    """
    from pyscf import gto

    a = np.asarray(matrix)
    if (
        a.shape != (12, 12)
        or np.iscomplexobj(a)
        or not np.isfinite(a).all()
        or not np.allclose(a, a.T, rtol=0, atol=1e-11)
    ):
        raise ValueError("expected a real symmetric Ce 4f+5d operator")
    _, _, _, phase = _native(orbs, bsp)
    signs = np.repeat(phase, [6, 8, 4, 6])
    u = (
        block_diag(f, d) * signs
        for f, d in zip(gto.mole.sph2spinor_l(3), gto.mole.sph2spinor_l(2), strict=True)
    )
    return sum(t.conj().T @ a @ t for t in u)


def _dipole(mf, active, orbs, bsp):
    """Static length E1 in e*a0. Both AO indices include ligand amplitudes."""
    c = np.asarray(active)
    s, occ = _occupied(mf)
    if (
        c.shape != (mf.mol.nao, 12)
        or np.iscomplexobj(c)
        or not np.allclose(c.T @ s @ c, np.eye(12), atol=1e-10, rtol=0)
        or not np.allclose(occ.T @ s @ c, 0, atol=1e-10)
    ):
        raise ValueError("expected orthonormal 4f+5d virtual frame")
    with mf.mol.with_common_orig(mf.mol.atom_coord(0)):
        mu = -mf.mol.intor_symmetric("int1e_r", comp=3)
    return np.stack([lift(x, orbs, bsp) for x in c.T @ mu @ c])


def dipole_strength(mf, active, orbs, bsp, h):
    """Five E1 oscillator strengths, averaged over the lower Kramers pair.

    The active frame must be the one used to construct the Hamiltonian h
    in Ha. The dipole includes all its explicit atoms, without retardation,
    magnetic terms, local-field factors or a screened photon vertex.
    """
    from atomx.properties.transitions.chiroptical import compute_chiroptical_transitions

    h = np.asarray(h)
    if (
        h.shape != (24, 24)
        or not np.isfinite(h).all()
        or not np.allclose(h, h.conj().T, rtol=0, atol=1e-11)
    ):
        raise ValueError("expected a Hermitian Ce Hamiltonian")
    e, u = np.linalg.eigh(h)
    d = np.sum(abs(u[14:]) ** 2, axis=0)
    if (
        max(d[:14]) >= 0.5
        or min(d[14:]) <= 0.5
        or not np.allclose(e[::2], e[1::2], rtol=0, atol=1e-11)
        or e[2] - e[1] <= 1e-11
        or np.min(e[14::2] - e[13:-1:2]) <= 1e-11
    ):
        raise ValueError("expected resolved Kramers pairs and distinct 4f/5d manifolds")
    mu = _dipole(mf, active, orbs, bsp)
    lines = compute_chiroptical_transitions(
        e,
        u,
        mu,
        np.zeros_like(mu),
        lower_indices=[0, 1],
        upper_indices=range(14, 24),
        min_omega_ha=0,
    )
    return [
        sum(t.oscillator_strength for t in lines if t.upper // 2 == k) / 2
        for k in range(7, 12)
    ]
