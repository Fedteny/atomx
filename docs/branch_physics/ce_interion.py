"""Full four-center field of a jointly orthogonalized frozen O(2-) shell.

Two transparent approximations remain: the occupied span comes from
spherical ions of the unperturbed host, and the diagonal atomic penalty is
carried by symmetric orthogonalization, not recomputed from a lattice Fock
matrix. No basis set or threshold is inferred from optical observations.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.distance import cdist

from docs.branch_physics import ce_aimp, ce_ground, ce_host, ce_outer_exact


def orthogonalize(c, s, b):
    """Joint one-spin projector and penalty in a nonorthogonal AO basis."""
    if (
        c.ndim != 2
        or s.shape != (len(c), len(c))
        or b.shape != (c.shape[1],) * 2
        or any(not np.isrealobj(a) or not np.isfinite(a).all() for a in (s, c, b))
        or any(not np.allclose(a, a.T, rtol=0, atol=1e-11) for a in (s, b))
    ):
        raise ValueError("invalid real overlap, occupied span or penalty")
    g = c.T @ s @ c
    e, u = np.linalg.eigh(g)
    if e[0] <= 0 or np.linalg.eigvalsh(b)[0] <= 0:
        raise ValueError("singular occupied span or nonpositive penalty")
    y = c @ ((u / np.sqrt(e)) @ u.T)
    p = y @ y.T
    n = c.shape[1]
    residual = float(np.linalg.norm(y.T @ s @ y - np.eye(n)))
    charge = float(2 * np.einsum("ij,ij", p, s))
    defect = float(np.linalg.norm(p @ s @ p - p))
    if not (residual < 1e-10 and defect < 1e-10 and abs(charge - 2 * n) < 1e-9):
        raise ArithmeticError("loss of orthogonality, idempotence or charge")
    return (
        p,
        y @ b @ y.T,
        dict(
            metric_min=float(e[0]),
            metric_max=float(e[-1]),
            orthogonality=residual,
            defect=defect,
            electrons=charge,
            independent_defect=float(np.linalg.norm(c @ (g - np.eye(n)) @ c.T)),
        ),
    )


def exterior(shape, basis, points):
    """Recover atomic occupied span and the full penalty in contracted sp AOs."""
    from pyscf import gto

    primitive, d, _, penalty, info = ce_aimp.ion(shape, basis)
    ion, dm, n = ce_outer_exact.contract(basis, primitive, d)
    sp = [sh for sh in ion._basis["O"] if sh[0] < 2]
    o = gto.M(
        atom=[("O", x) for x in points],
        basis={"O": sp},
        unit="Bohr",
        charge=-2 * len(points),
        verbose=0,
    )
    m = len(dm)
    if o.nao != len(points) * m or o.nbas != len(points) * n:
        raise ValueError("mismatched exterior shells")
    # Gauge of the rank-five factor is arbitrary. Transport the *matrix*
    # in that gauge, not atomic energies attached to columns of the factor.
    w, v = np.linalg.eigh((dm + dm.T) * 0.5)
    c = v[:, -5:] * np.sqrt(w[-5:])
    tm = ion.decontract_basis(aggregate=True)[1][:, :m]
    u = tm @ c
    su = primitive.intor_symmetric("int1e_ovlp") @ u
    b = su.T @ penalty @ su
    b = (b + b.T) * 0.5
    if not (
        np.linalg.norm(u @ b @ u.T - penalty) < 1e-10
        and np.linalg.norm(c @ c.T - dm) < 1e-12
        and np.linalg.norm(u.T @ su - np.eye(5)) < 1e-12
    ):
        raise ArithmeticError("atomic reconstruction")
    s = o.intor_symmetric("int1e_ovlp")
    t = block_diag(*([c] * len(points)))
    pred = block_diag(*([b] * len(points)))
    p, joint, diagnostics = orthogonalize(t, s, pred)
    independent = t @ pred @ t.T
    info.update(
        diagnostics,
        orbitals=len(p),
        count=len(points),
        outer_radius_A=float(max(np.linalg.norm(points, axis=1)) * ce_host.ANGSTROM),
        basis_hash=hashlib.sha256(repr(o._basis).encode()).hexdigest(),
        geometry_hash=hashlib.sha256(points.tobytes()).hexdigest(),
    )
    return o, p, joint, independent, info


def _plan(points, reduce):
    """One row per orbit. Distinct orbits contribute both exchange orientations."""
    if not reduce:
        return [(i, 0, len(points), 1) for i in range(len(points))]
    ids, mult = ce_ground._orbits(points)
    order = np.argsort(ids)
    jobs = []
    for a, w in zip(ids[order], mult[order], strict=True):
        if (
            a + w > len(points)
            or np.ptp(np.linalg.norm(points[a : a + w], axis=1)) > 1e-9
        ):
            raise ValueError("exterior orbits not consecutive")
        # Verify that this entire consecutive subset is a single closed orbit.
        if len(ce_ground._orbits(points[a : a + w])[0]) != 1:
            raise ValueError("split exterior orbit")
        jobs.append((a, a, a + w, w))
        if a + w < len(points):
            jobs.append((a, a + w, len(points), 2 * w))
    if sum((end - beg) * w for _, beg, end, w in jobs) != len(points) ** 2:
        raise ArithmeticError("incomplete exterior pair map")
    return sorted(jobs, key=lambda z: z[1] - z[2])


def direct(m, o, p, points, workers, *, reduce):
    """Exact contraction of the inter-ion spin density with all cluster pairs."""
    from pyscf.scf import jk

    n = o.nbas // len(points)
    m0 = o.nao // len(points)
    if not (
        np.array_equal(o.atom_coords(), points)
        and p.shape == (o.nao, o.nao)
        and np.linalg.norm(p - p.T) < 1e-11
        and 1 <= workers <= 6
    ):
        raise ValueError("inconsistent exterior ordering or density")
    jobs = _plan(points, reduce)

    def block(job):
        i, a, b, weight = job
        sl = (n * i, n * (i + 1), n * a, n * b)
        dm = p[i * m0 : (i + 1) * m0, a * m0 : b * m0]
        j = jk.get_jk(
            (o, o, m, m),
            dm.T.copy(),
            scripts="ijkl,ji->kl",
            aosym="s2kl",
            hermi=1,
            shls_slice=(*sl, 0, m.nbas, 0, m.nbas),
        )
        k = jk.get_jk(
            (m, o, o, m),
            dm.copy(),
            scripts="ijkl,jk->il",
            shls_slice=(0, m.nbas, *sl, 0, m.nbas),
        )
        return weight * np.stack([2 * j, -k])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        v = sum(pool.map(block, jobs))
    if reduce:
        c, sc, labels = ce_ground._basis(m)
        z = c.T @ v @ c
        z[:, labels[:, None] != labels] = 0
        v = sc @ z @ sc.T
    return (v + v.transpose(0, 2, 1)) * 0.5, len(jobs)


def field(m, shape, basis, count, workers, *, reduce=True):
    """Return the penetration, negative K, joint and independent penalties.

    Both J and K use the joint density. The independent penalty is supplied
    only for a controlled ablation. The surrounding lattice already includes
    the oxygen monopoles. No additional fitted interaction or dipole.
    """
    from pyscf import gto

    start = perf_counter()
    if (
        count not in (8, 32, 64)
        or m.nao > 800
        or not np.allclose(m.atom_coords()[1:], shape[4][:8], atol=1e-10, rtol=0)
    ):
        raise ValueError("unregistered cage or exterior size")
    points = ce_aimp.centers(shape, count)
    o, p, b, b0, info = exterior(shape, basis, points)
    v = gto.intor_cross("int1e_ovlp", m, o)
    penalty = v @ b @ v.T
    old = v @ b0 @ v.T
    # Oxygen charge -2 plus the original point-charge contribution cancel.
    # Electrons see 2J-10/r and nuclei the opposite potential.
    mono = m.intor("int1e_grids", hermi=1, grids=points).sum(axis=0)
    xyz = m.atom_coords()
    nuclear = 10 * np.sum(1 / cdist(xyz, points), axis=1)
    for i, x in enumerate(xyz):
        with o.with_rinv_origin(x):
            nuclear[i] -= 2 * np.einsum("ij,ij", o.intor_symmetric("int1e_rinv"), p)
    enuc = float(m.atom_charges() @ nuclear)
    prepared = perf_counter()
    (j, k), jobs = direct(m, o, p, points, workers, reduce=reduce)
    direct_s = perf_counter() - prepared
    ops = np.stack([j - 10 * mono, k, penalty, old])
    ops = 0.5 * (ops + ops.transpose(0, 2, 1))
    if not (
        np.isfinite(enuc)
        and np.isfinite(ops).all()
        and np.linalg.eigvalsh(k)[-1] < 1e-9
        and np.linalg.eigvalsh(penalty)[0] > -1e-9
    ):
        raise ArithmeticError("invalid exchange or penalty sign")
    info.update(
        prep_s=prepared - start,
        direct_s=direct_s,
        wall_s=perf_counter() - start,
        chunks=jobs,
        nuclear_Ha=enuc,
        workers=workers,
        operator_sha256=hashlib.sha256(ops.tobytes()).hexdigest(),
    )
    return ops, enuc, info
