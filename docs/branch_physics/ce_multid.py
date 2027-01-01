"""Ce(III) radial polarization and a pole-safe matrix Dyson embedding.

All energies are Hartree unless labelled. New d functions span complete
multiplets of the scalar Ce reference. They polarize a 4f+5d manifold,
not a fitted excited shell. Only the low effective operators are lifted
onto the four native subshells. Response is restricted to SVP: TDHF and
a dynamic dipole exterior screen a direct electron leg. No extra SOX,
static COHSEX, optical vertex or repeated attachment relaxation is added.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import polar

from docs.branch_physics import (
    ce_angles,
    ce_gamma,
    ce_gwfast,
    ce_host,
    ce_joint,
    ce_modes,
    ce_oxygen,
    ce_precision,
    ce_project,
    ce_response,
    ce_speed,
    ce_structure,
    ce_tdhf,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_mg

BASE = Path(ce_precision.__file__).with_suffix(".json")
RANKS = (1, 2, 3)
LOW = 12


def _channels(gas, cg):
    """The next two d multiplets from radial scalar ECP HF.

    In _gas_shell, occ identifies roots to skip. It never enters the
    Fock here. The second and third virtual d functions stay unoccupied.
    """
    s, occ = ce_project._occupied(gas)
    f = gas.get_fock()
    d = cg[:, 7:]
    out = []
    for _ in RANKS[1:]:
        c, e = ce_project._gas_shell(gas.mol, s, np.column_stack((occ, d)), f, 2)
        out.append((c, e))
        d = np.column_stack((d, c))
    if not np.allclose(d.T @ s @ d, np.eye(d.shape[1]), atol=1e-10, rtol=0):
        raise ArithmeticError("nonorthogonal radial basis")
    return out


def _expand(mf, frame, d):
    """Nested metric projection, keeping the original lower frame fixed."""
    s, occ = ce_project._occupied(mf)
    raw = np.pad(d, ((0, len(s) - len(d)), (0, 0)))
    x, weight, error = ce_project._exclude(raw, s, np.column_stack((occ, frame)))
    return np.column_stack((frame, x)), dict(min_norm2=weight, residual=error)


def _align(e, columns):
    """Symmetric orthogonalization, then polar alignment to the low frame."""
    n = len(e)
    if columns.ndim != 2 or columns.shape[1] != n or len(columns) < n:
        raise ValueError("inconsistent projected dimension")
    states, gram = polar(columns)
    coeff, projection = polar(states[:n].T)
    sv = float(np.linalg.eigvalsh(gram)[0])
    overlap = float(np.linalg.eigvalsh(projection)[0] ** 2)
    if sv < 1e-6 or not overlap > 0.5:
        raise ArithmeticError("lost low radial subspace")
    return (
        coeff.T @ (e[:, None] * coeff),
        states @ coeff,
        dict(
            minimum_singular=sv,
            min_low_norm2=overlap,
            higher_radial_per_state=np.sum(states[n:] ** 2, axis=0).tolist(),
        ),
    )


def _reduce(f, n):
    """Lowest complete gapped n-dimensional sector of the radial Ritz problem."""
    e, u = np.linalg.eigh(f)
    if n < len(e) and e[n] - e[n - 1] <= 1e-8:
        raise ArithmeticError("ambiguous radial boundary")
    return _align(e[:n], u[:, :n])


def _roots(f, poles, left, lower, upper, n):
    """Low eigenvalue branches of a Hermitian arrowhead in a central pole gap.

    No self-energy is evaluated on the upper d shell. Every external
    coupling enters each matrix solve. Positive residue outer products
    make every ordered eigenvalue of H(E)-E strictly decreasing.
    """
    m = len(f)
    if (
        f.shape != (m, m)
        or not 0 < n <= m
        or left.shape != (m, len(poles))
        or not np.allclose(f, f.T, atol=1e-11, rtol=0)
        or not np.isfinite(poles).all()
        or not np.isfinite(left).all()
        or np.any((poles > lower) & (poles < upper))
    ):
        raise ValueError("invalid self-energy or central gap")
    start = np.linalg.eigvalsh(f)
    if not lower < start[0] <= start[n - 1] < upper:
        raise ArithmeticError("low radial roots outside analytic interval")
    roots = []
    states = []
    z = []
    residual = []
    for k, x in enumerate(start[:n]):
        for _ in range(16):
            inv = 1 / (x - poles)
            h = f + (left * inv) @ left.T
            e, u = np.linalg.eigh(h)
            v = u[:, k]
            r = float(np.linalg.norm(h @ v - x * v))
            tail = (v @ left) * inv
            norm = 1 + tail @ tail
            if not np.isfinite(norm):
                raise ArithmeticError("nonfinite Dyson norm")
            if r < 1e-12:
                if k + 1 == n and n < len(e) and e[n] - e[n - 1] <= 1e-8:
                    raise ArithmeticError("ambiguous Dyson subspace boundary")
                break
            x = x + (e[k] - x) / norm
            if not lower < x < upper:
                raise ArithmeticError("Dyson iterate crossed the central pole margin")
        else:
            raise ArithmeticError("Dyson iteration did not converge")
        roots.append(float(x))
        states.append(v)
        z.append(float(1 / norm))
        residual.append(r)
    if np.any(np.diff(roots) < -1e-11):
        raise ArithmeticError("crossed Dyson roots")
    h, c, report = _align(np.asarray(roots), np.array(states).T)
    report.update(
        energies_Ha=roots,
        residue=z,
        residual_Ha=residual,
        min_margin_Ha=min(roots[0] - lower, upper - roots[-1]),
        highest_bare_Ha=float(start[-1]),
        gap_Ha=[float(lower), float(upper)],
    )
    return h, c, report


def _response(mf, active, bath):
    """Symmetry split the PH and dipole blocks only. Keep all external legs."""
    start = perf_counter()
    split = bath is not None
    err = 0.0
    if split:
        ce_response._spaces(mf, active)
        mf, labels, err = ce_modes.canonical(mf)
    occ, vir, gaps = ce_response._spaces(mf, active)
    no, nv = gaps.shape
    na = mf.with_df.get_naoaux()
    n = active.shape[1]
    nf = 0 if bath is None else len(bath)
    total = gaps.size + nf
    nmo = no + nv
    if nmo != mf.mol.nao or nmo > 173 or n > 17 or gaps.size > 6360 or nf > 480:
        raise MemoryError("response limited to the SVP measurement")
    estimate = ce_tdhf._budget(gaps.size, na + nf, nmo, n)
    estimate += 8 * (6 * total**2 + 8 * n * nmo * total)
    if estimate > 9 * 1024**3:
        raise MemoryError("dynamic response workspace exceeds 9 GiB")
    eps = np.r_[mf.mo_energy[mf.mo_occ == 2], mf.mo_energy[mf.mo_occ == 0]]
    stiffness, field, il, freq = ce_modes.exterior(
        mf, bath, 0.75 if split else None, split
    )
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active, field)
    plus, minus = ce_tdhf._blocks(
        mf.with_df, occ, vir, gaps, ph[:na], include_minus=True
    )
    charge = ph[na:]
    pair = source[:, :, n:]
    direct = pair[:na].reshape(na, -1).T @ ph[:na]
    ext = pair[na:].reshape(nf, n * nmo).T
    leakage = 0.0
    if split:
        pl = (labels[mf.mo_occ == 2, None] ^ labels[mf.mo_occ == 0]).ravel()
        leakage = max(
            ce_gamma._check(plus, pl, pl),
            ce_gamma._check(minus, pl, pl),
            ce_gamma._check(charge, il, pl),
            ce_gamma._check(stiffness, il, il),
        )
    else:
        pl = np.zeros(gaps.size, int)
    signs = np.where(np.arange(nmo) < no, 1.0, -1.0)
    static = np.zeros((n, n))
    modes = []
    residues = []
    positions = []
    for ir in np.unique(np.r_[il, pl]):
        i = np.flatnonzero(pl == ir)
        b = np.flatnonzero(il == ir)
        w, p, q, mu, r = ce_modes.solve(
            plus[np.ix_(i, i)],
            minus[np.ix_(i, i)],
            charge[np.ix_(b, i)],
            stiffness[np.ix_(b, b)],
        )
        left = np.sqrt(2.0) * (direct[:, i] @ p)
        if len(b):
            left -= ext[:, b] @ mu / np.sqrt(2.0)
        left = left.reshape(n, -1)
        static += (left * (signs[:, None] / w).ravel()) @ left.T
        positions.append((eps[:, None] - signs[:, None] * w).ravel())
        residues.append(left)
        modes.append(dict(size=len(w), minimum_Ha=float(w[0]), residual=r))
    del plus, minus, direct, source
    lowest = min(row["minimum_Ha"] for row in modes)
    if sum(row["size"] for row in modes) != total:
        raise ArithmeticError("incomplete response")
    coh, sex, limit = ce_tdhf.terms(mf, active, bath=bath)
    closure = float(np.max(np.abs(static - coh - sex)))
    if not closure < 1e-10:
        raise ArithmeticError("independent static limit failed")
    poles = np.concatenate(positions)
    left = np.column_stack(residues)
    lower, upper = eps[no - 1] - lowest, eps[no] + lowest
    f = active.T @ mf.get_fock() @ active
    terms = {}
    for m in (LOW, n):
        h, c, report = _roots(f[:m, :m], poles, left[:m], lower, upper, LOW)
        terms[f"dynamic{m}"] = (h, active[:, :m] @ c, report)
    return terms, dict(
        modes=modes,
        static_residual_Ha=closure,
        static=limit,
        estimated_workspace_bytes=estimate,
        n_ph=gaps.size,
        n_bath=nf,
        fn_Ha=freq,
        canonical_residual=err,
        offblock=leakage,
        n_poles=len(poles),
        wall_s=perf_counter() - start,
    )


def _endpoint(gas, mf, channels, bath, screen):
    _, c, _, proj = ce_project.project(gas, mf)
    active, dress = ce_host.dress(mf, c)
    f = mf.get_fock()
    methods = {"dressed": (active.T @ f @ active, active, dress)}
    report = dict(
        reference=ce_joint._audit(mf, ce_oxygen.AUX), projection=proj, radial={}
    )
    for k in RANKS:
        if k > 1:
            c, audit = _expand(mf, c, channels[k - 2][0])
            report["radial"][str(k)] = audit
        # Diagonalize only the stated Ritz space. An additional ligand
        # self-energy on this branch would count radial relaxation twice.
        try:
            h, u, info = _reduce(c.T @ f @ c, LOW)
        except ArithmeticError as error:
            report["radial"][str(k)]["unresolved"] = str(error)
            continue
        methods[f"radial{k}"] = (h, c @ u, info)
    if screen:
        large, report["augmented"] = _expand(mf, active, channels[0][0])
        terms, report["response"] = _response(mf, large, bath)
        methods.update(terms)
    report["spaces"] = {
        key: dict(info, levels_Ha=np.linalg.eigvalsh(h).tolist())
        for key, (h, _, info) in methods.items()
    }
    return methods, report


def _compute(basis, ion):
    t = perf_counter()
    shape = ce_angles.geometry("B_dir")
    g, r, initial = ce_joint._initial(shape, basis)
    r.mol.max_memory = 4200
    gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
    del g, r
    ghost, _, _ = ce_oxygen._ghost(gas, ref)
    cluster, bath, pol = ce_modes.polarize(ref, 0.75, geometry=shape)
    cg = ce_project.project(gas, cluster)[0]
    channels = _channels(gas, cg)
    prepared = perf_counter() - t
    print(basis, "built", prepared, flush=True)
    dynamic = basis == ce_oxygen.BASIS[0]
    left, lr = _endpoint(gas, ghost, channels, None, dynamic)
    right, rr = _endpoint(gas, cluster, channels, bath, dynamic)
    orbs, bsp, diag = ion
    bands = {}
    frames = {}
    for key, (h, active, _) in right.items():
        if key not in left:
            continue
        g = left[key][0]
        delta = h - g
        full = np.diag(diag) + ce_project.lift(delta, orbs, bsp)
        out = ce_vertex._bands(cluster, active, orbs, bsp, full)
        bands[key] = dict(out, increment_cm1=ce_host._summary(delta))
        frames[key] = (active, left[key][1])
    old = json.loads(BASE.read_bytes())["results"][basis]["bands"]["counterpoise"]
    error = {}
    for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        error[k] = float(np.max(abs(np.subtract(old[k], bands["dressed"][k]))))
        if not error[k] < tol:
            raise ArithmeticError("matched historical reference changed")
    print(basis, {k: z["bands_cm1"][:2] for k, z in bands.items()}, flush=True)
    row = dict(
        initial=initial,
        polarization=pol,
        channels_Ha=[e for _, e in channels],
        gas=ce_joint._audit(gas, ce_oxygen.AUX),
        ghost=lr,
        cluster=rr,
        bands=bands,
        reference_error=error,
        preparation_s=prepared,
        wall_s=perf_counter() - t,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return row, frames


def identity():
    source = ce_precision.identity()
    source.update(
        baseline="f914803b490520d852a0b61feebd0be9229e9a23",
        radial_splines=120,
        scalar_d_shell_counts=RANKS,
        screened_basis=ce_oxygen.BASIS[0],
    )
    for p in (
        __file__,
        BASE,
        ce_precision.__file__,
        ce_gamma.__file__,
        ce_response.__file__,
        ce_tdhf.__file__,
        ce_modes.__file__,
    ):
        f = Path(p).resolve()
        source["sha256"][str(f.relative_to(BASE.parents[2]))] = ce_structure.sha(f)
    return source


def run(db):
    source = identity()
    if len(source["affinity"]) != 2 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("pin two CPU cores with one thread per library")
    load = [os.getloadavg()[0]]
    t, cpu = perf_counter(), os.times()
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        orbs, bsp, diag, ion = pool.submit(ce_gwfast.solve, 120).result()
    base = json.loads(BASE.read_bytes())
    check = ce_speed.check_ion(ion, base["ion"])
    load.append(os.getloadavg()[0])
    print("gas", perf_counter() - t, flush=True)
    rows = {}
    frames = {}
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        order = (ce_oxygen.BASIS[2], ce_oxygen.BASIS[0], ce_oxygen.BASIS[1])
        jobs = {b: pool.submit(_compute, b, (orbs, bsp, diag)) for b in order}
        for b in ce_oxygen.BASIS:
            rows[b], frames[b] = jobs[b].result()
            load.append(os.getloadavg()[0])
    obs = ce_vertex.score(ion, db)
    studies = {"paterek": ce_efg.read(db), "zapadlik": ce_mg.read(db)}
    for row in rows.values():
        for pred in row["bands"].values():
            pred.update(ce_precision.score(pred["bands_cm1"], obs, studies))
    overlap = {
        k: ce_oxygen._principal_angles({b: f[k] for b, f in frames.items()})
        for k in frames[ce_oxygen.BASIS[0]]
        if all(k in f for f in frames.values())
    }
    if identity() != source:
        raise RuntimeError("changed calculation input")
    return dict(
        source=source,
        ion=ion,
        check_ion=check,
        results=rows,
        subspace_overlaps=overlap,
        studies=studies,
        load=load,
        load_ok=max(load) < 16,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        max_child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
