"""An explicit CeO16 quantum region with clamped or fully relaxed exterior O.

The same 186-electron RHF functional and 152 induced dipoles are used in
both trials. The clamp fixes an occupied *span*, not a list of canonical
orbitals. All virtual directions remain available to the other electrons.
After release only total occupancy has physical meaning. Attachment uses
the same counterpoise and bare length operator in both calculations.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_aimp,
    ce_bath,
    ce_environment,
    ce_field_fast,
    ce_ground,
    ce_highfield,
    ce_interion,
    ce_joint,
    ce_oxygen,
    ce_quickfield,
    ce_yag,
)


def boundary(shape, outer):
    """Retain the 14 relaxed cations plus remaining first neighbors of each new O."""
    cell, sites, q, old, new, atoms = shape
    if not (outer.shape == (8, 3) and np.array_equal(q, np.repeat([3, -2], [64, 96]))):
        raise ValueError("expected eight exterior oxygens in ordered YAG")
    xyz = list(new[8:])
    labels = list(atoms[8:])
    used = list(old[8:])
    offsets = cell * np.array(list(product(range(-1, 2), repeat=3)))
    for name, src in (("Al", sites[24:64]), ("Y", sites[:24])):
        images = (src + offsets[:, None, :]).reshape(-1, 3)
        r = cdist(outer, images)
        ids = np.argsort(r, axis=1)
        d = np.take_along_axis(r, ids[:, :3], axis=1)
        if not (np.all(d[:, 2] - d[:, 1] > 1e-8) and np.min(d) > 1e-8):
            raise ArithmeticError("ambiguous first shell of exterior ion")
        for point in images[np.unique(ids[:, :2])]:
            if np.linalg.norm(point) < 1e-9:
                raise ValueError("outer shell includes an original ligand")
            if min(np.linalg.norm(used - point, axis=1)) > 1e-9:
                labels.append(name)
                used.append(point)
                xyz.append(point)
    coords = np.array(xyz)
    ce_ground._orbits(coords, np.array([name == "Y" for name in labels], int))
    return labels, coords


def _static(m, shape, outer, frame):
    """Neutral lattice reference with Y+16 oxygen point sites removed exactly once."""
    cell, xyz, q, old, new, _ = shape
    omit = np.vstack([np.zeros(3), old[:8], outer])
    field = ewald([cell] * 3, xyz, q, omit, *ce_environment._EWALD)
    labels, x = boundary(shape, outer)
    ions = ce_ground._ions(labels, x, False)
    atoms = m.atom_coords()
    if not (
        np.array_equal(atoms, np.vstack([np.zeros(3), new[:8], outer]))
        and np.sum(field.charges[field.omit]) == 3 - 2 * 16
    ):
        raise ValueError("inconsistent explicit and formal lattice sites")
    # All cation charges remain in the lattice. Add short-range ECP terms
    # for each plus the finite electrostatic shift of the first 14 sites.
    enuc = m.energy_nuc() + m.atom_charges() @ (
        field.at(atoms)
        + 3 * (1 / cdist(atoms, new[8:]) - 1 / cdist(atoms, old[8:])).sum(axis=1)
    )
    h = m.intor_symmetric("int1e_kin") + m.intor_symmetric("int1e_nuc")
    h += (m + ions).intor("ECPscalar", hermi=1, shls_slice=(0, m.nbas, 0, m.nbas))
    v = m.intor("int1e_grids", hermi=1, grids=np.vstack([old[8:], new[8:]]))
    h += 3 * (v[:14] - v[14:]).sum(axis=0)
    if frame is None:
        h -= field.potential_matrix(m)
    else:
        h -= ce_ground._representative(field).potential_matrix(m)
        c, sc, g = frame
        a = c.T @ h @ c
        a[g[:, None] != g] = 0
        h = sc @ a @ sc.T
    return 0.5 * (h + h.T), float(enuc)


def _bath(m, shape, outer):
    cell, sites, q, old, new, _ = shape
    points = ce_bath._centers(cell, sites, q, np.vstack([old[:8], outer]), 0.75)
    if len(points) != 152 or np.min(cdist(points, outer)) < 1e-8:
        raise ArithmeticError("double counted exterior oxygen")
    eps = ce_yag.EPS_ELECTRONIC
    alpha = 3 * cell**3 / (4 * np.pi * 96) * (eps - 1) / (eps + 2)
    a = ce_bath._dipoles(points, alpha)
    const = ce_bath._sources(points, m.atom_coords(), m.atom_charges())
    const += ce_bath._sources(points, new[8:], np.full(14, 3.0))
    const -= ce_bath._sources(
        points,
        np.vstack([np.zeros(3), old, outer]),
        np.repeat([3.0, -2.0, 3.0, -2.0], [1, 8, 14, 8]),
    )
    l = cholesky(a, lower=True)
    field = ce_bath._fields(m, points)
    return SimpleNamespace(
        points=points,
        a=a,
        const=const,
        field=field,
        u=solve_triangular(l, const, lower=True),
        bath=solve_triangular(l, field, lower=True),
    )


def _molecule(shape, outer, inner, ext, ghost):
    from pyscf import gto

    p = "ghost-" if ghost else ""
    m = gto.M(
        atom=[("Ce", np.zeros(3))]
        + [(p + "O1", x) for x in shape[4][:8]]
        + [(p + "O2", x) for x in outer],
        basis={"Ce": ce_environment._CE, p + "O1": inner, p + "O2": ext},
        ecp={"Ce": ce_environment._CE},
        unit="bohr",
        charge=4 if ghost else -28,
        verbose=0,
        max_memory=13000,
    )
    if m.nelectron != (26 if ghost else 186):
        raise ValueError("incorrect electron count")
    return m


def fixed_space(shape, outer, ext, m, s):
    """Embed the exact rank-40 exterior density in the common untrimmed AO basis."""
    from pyscf import gto

    o, p, _, _, audit = ce_interion.exterior(shape, ext, outer)
    weights, states = np.linalg.eigh(p)
    x = states[:, -40:] * np.sqrt(weights[-40:])
    cross = gto.intor_cross("int1e_ovlp", m, o)
    occupied = np.linalg.solve(s, cross @ x)
    if not (
        np.linalg.norm(x @ x.T - p) < 1e-10
        and np.linalg.norm(occupied.T @ s @ occupied - np.eye(40)) < 1e-10
    ):
        raise ArithmeticError("exterior span not represented")
    return occupied, audit


def complement(c, s, occupied):
    """Complete metric complement to a fixed occupied span, without a penalty."""
    n = occupied.shape[1]
    if not (
        c.shape == s.shape == (len(occupied),) * 2
        and np.linalg.norm(c.T @ s @ c - np.eye(len(c))) < 1e-9
        and np.linalg.norm(occupied.T @ s @ occupied - np.eye(n)) < 1e-10
    ):
        raise ValueError("incompatible metric or occupied basis")
    q = np.linalg.qr(c.T @ s @ occupied, mode="complete")[0]
    y = c @ q[:, n:]
    if not np.linalg.norm(y.T @ s @ occupied) < 1e-10:
        raise ArithmeticError("lost strong orthogonality")
    return y


def induced(env, dm):
    """Value and AO derivative of the minimized dipole functional."""
    from pyscf import lib

    src = env.u + env.bath @ ce_bath._pair(dm)
    return -0.5 * (src @ src), -lib.unpack_tril(env.bath.T @ src)


def _audit(mf, op, env, coeff, fixed, scf_energy, scf_fock):
    """Independent full AO density fitting and full Cartesian field solve."""
    from pyscf import lib

    n = mf.mol.nelectron // 2
    occ, vir = coeff[:, :n], coeff[:, n:]
    s = mf.get_ovlp()
    dm = mf.make_rdm1()
    j, k = ce_quickfield.audit_jk(mf.with_df._cderi, dm, occ, op.pool)
    v = j - 0.5 * k
    rhs = env.const + env.field @ ce_bath._pair(dm)
    u = np.linalg.solve(env.a, rhs)
    h = env.h - lib.unpack_tril(env.field.T @ u)
    energy = env.nuc + np.einsum("ij,ij", env.h + 0.5 * v, dm) - 0.5 * u @ rhs
    f = h + v
    relaxed = occ[:, fixed:]
    full = 2 * vir.T @ f @ occ
    gap = (
        np.linalg.eigvalsh(vir.T @ f @ vir)[0]
        - np.linalg.eigvalsh(relaxed.T @ f @ relaxed)[-1]
    )
    audit = dict(
        electrons=float(np.sum(s * dm)),
        idempotency=float(np.linalg.norm(dm @ s @ dm - 2 * dm)),
        metric=float(np.linalg.norm(coeff.T @ s @ coeff - np.eye(len(coeff)))),
        orthogonality=float(np.linalg.norm(occ[:, :fixed].T @ s @ relaxed)),
        retained_gradient_Ha=float(np.linalg.norm(full[:, fixed:])),
        frozen_gradient_Ha=float(np.linalg.norm(full[:, :fixed])),
        dipole_residual=float(np.linalg.norm(env.a @ u - rhs)),
        energy_residual_Ha=float(abs(energy - scf_energy)),
        fock_residual_Ha=float(np.linalg.norm(f - scf_fock)),
        relaxed_gap_Ha=float(gap),
        energy_Ha=float(energy),
        polarization_Ha=float(-0.5 * u @ rhs),
    )
    if not (
        abs(audit["electrons"] - 2 * n) < 1e-9
        and audit["idempotency"] < 1e-8
        and audit["metric"] < 1e-9
        and audit["orthogonality"] < 1e-10
        and audit["retained_gradient_Ha"] < 1e-10
        and audit["dipole_residual"] < 1e-10
        and audit["energy_residual_Ha"] < 1e-8
        and audit["fock_residual_Ha"] < 1e-8
        and gap > 0
    ):
        raise ArithmeticError(f"failed full audit {audit}")
    mf.get_hcore = lambda *args: h
    mf.energy_nuc = lambda: env.nuc + 0.5 * u @ rhs - u @ env.const
    mf.e_tot = energy
    mf.converged = True
    return ce_highfield._view(mf, dm, j, k), audit


def constrained(host, op, env, seed, fixed):
    """Optimize the free occupied span in all AOs orthogonal to fixed columns."""
    t = perf_counter()
    mf = host.copy()
    n = mf.mol.nelectron // 2
    m = fixed.shape[1]
    s = mf.get_ovlp()
    x = complement(op.c, s, fixed)
    d = 0.5 * (x.T @ s @ seed @ s @ x)
    u = np.linalg.eigh(d)[1][:, ::-1]
    count = n - m
    history = []
    mf.mo_occ = np.r_[np.full(n, 2.0), np.zeros(len(s) - n)]
    for i in range(80):
        z = x @ u
        mf.mo_coeff = np.column_stack([fixed, z])
        dm = mf.make_rdm1()
        pol, v = induced(env, dm)
        veff = op.scalar(dm, 2 * n)
        e = env.nuc + np.sum(dm * (env.h + 0.5 * veff)) + pol
        f = env.h + veff + v
        a = x.T @ f @ x
        occ = u[:, :count]
        fd = (a @ occ) @ occ.T
        err = fd - fd.T
        residual = float(np.linalg.norm(err) * np.sqrt(2))
        if i == 0:
            initial = e
        if residual < 5e-11:
            break
        history = (history + [(a, err.ravel())])[-8:]
        errors = np.column_stack([h[1] for h in history])
        col = errors[:, -1]
        w = np.linalg.lstsq(errors[:, :-1] - col[:, None], -col, rcond=None)[0]
        trial = sum(
            t * y[0] for t, y in zip(np.r_[w, 1 - w.sum()], history, strict=True)
        )
        u = np.linalg.eigh(trial)[1]
    else:
        raise ArithmeticError(f"no stationary solution {residual}")
    mf.cycles = i + 1
    stop = perf_counter()
    view, audit = _audit(mf, op, env, mf.mo_coeff, m, e, f)
    audit.update(
        cycles=mf.cycles,
        scf_s=stop - t,
        wall_s=perf_counter() - t,
        initial_Ha=float(initial),
        clamped=m,
    )
    return view, audit


def _validate_counterpoise(m, g):
    if not (
        m.natm == g.natm == 17
        and m.nao == g.nao
        and m.nbas == g.nbas
        and np.array_equal(m.atom_coords(), g.atom_coords())
        and not m.cart
        and not g.cart
    ):
        raise ValueError("mismatched ghost geometry")
    for i in range(m.nbas):
        if not (
            m.bas_atom(i) == g.bas_atom(i)
            and m.bas_angular(i) == g.bas_angular(i)
            and np.array_equal(m.bas_exp(i), g.bas_exp(i))
            and np.array_equal(m.bas_ctr_coeff(i), g.bas_ctr_coeff(i))
        ):
            raise ValueError("mismatched ghost shell")
    if not np.array_equal(
        m.intor_symmetric("int1e_ovlp"), g.intor_symmetric("int1e_ovlp")
    ):
        raise ValueError("unmatched counterpoise metric")


def solve(shape, ext, inner, aux, workers=4):
    from pyscf import df

    start = perf_counter()
    outer = ce_aimp.centers(shape, 8)
    m = _molecule(shape, outer, inner, ext, False)
    host = ce_ground._reference(m)
    host.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "O1": aux, "O2": aux}
    trial = ce_ground._reference(_molecule(shape, outer, inner, ext, True))
    trial.with_df.auxbasis = {"Ce": ce_oxygen.AUX, "ghost-O1": aux, "ghost-O2": aux}
    trial.with_df.auxmol = df.addons.make_auxmol(trial.mol, trial.with_df.auxbasis)
    _validate_counterpoise(m, trial.mol)
    naux = trial.with_df.auxmol.nao
    n = m.nao
    pair = n * (n + 1) // 2
    budget = 8 * ((3 * naux + 2 * 456) * pair + 600 * n * n + 8 * naux * naux)
    print("size", m.nao, naux, budget / 2**30, flush=True)
    if naux != 2774 or n > 613 or budget > 18 * 2**30:
        raise MemoryError("exceeds CeO16 budget")
    frame = ce_ground._basis(m)
    gas = ce_ground._reference(ce_environment.molecule(None))
    gas.kernel()
    gr = ce_joint._audit(gas, ce_oxygen.AUX)
    s = host.get_ovlp()
    fixed, ion = fixed_space(shape, outer, ext, m, s)
    inner_mol = ce_environment.molecule(shape[4][:8], oxygen_basis=inner)
    guess = ce_environment._ionic_guess(gas, inner_mol, inner)
    seed = np.pad(guess, ((0, m.nao - inner_mol.nao),) * 2)
    with ThreadPoolExecutor(workers) as pool:
        static = pool.submit(_static, m.copy(), shape, outer, frame)
        bath = pool.submit(_bath, m.copy(), shape, outer)
        host.with_df.build()
        _validate_counterpoise(host.with_df.auxmol, trial.with_df.auxmol)
        if not isinstance(host.with_df._cderi, np.ndarray):
            raise MemoryError("DF must be resident")
        host.with_df._cderi.flags.writeable = False
        trial.with_df._cderi = host.with_df._cderi
        op = ce_field_fast.Factors(host, frame, pool)
        env = bath.result()
        env.h, env.nuc = static.result()
        print("prepared", perf_counter() - start, flush=True)
        ghost, gg = ce_quickfield.close(trial, ce_oxygen._bare(gas, trial), op)
        print("ghost", gg["energy_Ha"], gg["total_s"], flush=True)
        clamp, cf = constrained(host, op, env, seed, fixed)
        print("clamped", cf, flush=True)
        free, jr = constrained(host, op, env, clamp.make_rdm1(), fixed[:, :0])
        print("free", jr, flush=True)
        occ = free.mo_coeff[:, :93]
        left, sv, _ = np.linalg.svd(occ.T @ s @ fixed)
        rotated = occ @ left
        orth = np.linalg.norm(rotated[:, :40].T @ s @ rotated[:, 40:])
        if not (
            orth < 1e-10
            and sv[-1] ** 2 > 0.5
            and sv[0] < 1 + 1e-9
            and abs(cf["energy_Ha"] - jr["initial_Ha"]) < 1e-8
            and jr["energy_Ha"] <= cf["energy_Ha"]
        ):
            raise ArithmeticError("changed parent or nonvariational response")
        # Loss of projection onto the original span is not local charge transfer.
        change = dict(
            min_cos2=float(sv[-1] ** 2),
            outside_reference_electrons=float(2 * (40 - sv @ sv)),
            orthogonality=float(orth),
            energy_Ha=jr["energy_Ha"] - cf["energy_Ha"],
        )
        labels, x = boundary(shape, outer)
        key = [m._basis, m._ecp, host.with_df.auxmol._basis]
        return (
            gas,
            ghost,
            clamp,
            free,
            dict(
                response=change,
                Al=labels.count("Al"),
                Y=labels.count("Y"),
                dipoles=len(env.points),
                geometry_sha256=hashlib.sha256(
                    np.vstack([m.atom_coords(), x, env.points]).tobytes()
                ).hexdigest(),
                basis_sha256=hashlib.sha256(
                    json.dumps(key, sort_keys=True).encode()
                ).hexdigest(),
                gas=gr,
                ghost=gg,
                clamped=cf,
                free=jr,
                field=op.report,
                wall_s=perf_counter() - start,
                ion=ion,
                nao=m.nao,
                naux=naux,
                budget_bytes=budget,
            ),
        )
