"""Finite-screening fermion exchange at the ends of a mode resolvent.

Start from the same clamped electronic TDHF modes as ce_spin_screen.
Each complete singlet or triplet mode set is mapped onto its bare particle-
hole space by the orthogonal polar factor of X. This is the nearest
isometric identification in the Frobenius norm, not a microscopic identity
between a correlated mode and a free pair. It is covariant under orthogonal
changes of the bare frame and arbitrary rotations of degenerate modes.

In this identification the spectator can be exchanged with the particle
(2p1h) or hole (2h1p). Use Pi G(E) Pi with the fermion projector on each
external leg. This projects all external amplitudes, not the intermediate
Hamiltonian. A projected-Hamiltonian resolvent, particle-particle and
hole-hole ladders and a conserving photon vertex are outside this model.
All unlabelled energies are Hartree.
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
from scipy.linalg import eigh

from docs.branch_physics import (
    ce_angles,
    ce_fd,
    ce_gamma,
    ce_gwfast,
    ce_host,
    ce_joint,
    ce_modes,
    ce_multid,
    ce_oxygen,
    ce_pauli_bound,
    ce_precision,
    ce_project,
    ce_response,
    ce_screen_vertex,
    ce_speed,
    ce_spin_screen,
    ce_structure,
    ce_tdhf,
    ce_vertex,
)
from scripts.experimental_sources import ce_efg, ce_film, ce_mg

BASE = Path(ce_spin_screen.__file__).with_suffix(".json")
SPINS = ("singlet", "triplet")


def _isometry(p, q):
    """Use all modes. With no oscillator bath, X.T X - Y.T Y = I."""
    if (
        p.shape != q.shape
        or p.ndim != 2
        or not len(p)
        or len(p) != p.shape[1]
        or any(not np.isrealobj(z) or not np.isfinite(z).all() for z in (p, q))
    ):
        raise ValueError("complete real electronic mode sets required")
    metric = float(np.max(abs(p.T @ q - np.eye(len(p)))))
    if not metric < 1e-9:
        raise ArithmeticError("incorrect particle-hole metric")
    # X.T X = I + Y.T Y is bounded below by the identity. A divide-and-
    # conquer SVD failed on the real ghost reference. Evaluate the complete positive inverse square
    # root instead, with no singular-value clipping or truncation.
    x = (p + q) * 0.5
    e, b = eigh(x.T @ x, driver="evd", check_finite=False)
    if not e[0] > 0:
        raise ArithmeticError("nonpositive forward metric")
    d = np.sqrt(e)
    u = x @ ((b / d) @ b.T)
    err = float(np.max(abs(u.T @ u - np.eye(len(u)))))
    if not (d[0] >= 1 - 1e-9 and err < 1e-10):
        raise ArithmeticError("nonisometric change of frame")
    return u, dict(
        metric_error=metric,
        orthogonality_error=err,
        min_forward_singular=float(d[0]),
        max_forward_singular=float(d[-1]),
    )


def _exchange(legs):
    """Apply identical-leg exchange, including the spin recoupling.

    For external spin up, the three allowed spin strings are all up,
    up/down/down and down/down/up (spectator, hole, particle) on the
    particle branch. Interchange hole and particle labels on the hole
    branch. Exchanging equal species leaves string 1 fixed and swaps 2,3.
    In the two spin-doublet columns (1,1,0)/sqrt(2), (1,-1,2)/sqrt(6)
    this is [[1,sqrt(3)],[sqrt(3),-1]]/2. Its two eigenvalues have
    opposite signs. A scalar exchange of spatial labels alone is wrong.
    """
    if legs.ndim != 5 or legs.shape[0] != 2 or not np.isrealobj(legs):
        raise ValueError("expected both real spin channels")
    _, n, m, no, nv = legs.shape
    if min(n, no, nv) < 1 or m != no + nv:
        raise ValueError("incomplete spectator space")
    out = np.empty_like(legs, dtype=float)
    for b, k in ((slice(None, no), 3), (slice(no, None), 4)):
        singlet, triplet = legs[:, :, b].swapaxes(2, k)
        out[0, :, b] = 0.5 * (singlet + np.sqrt(3.0) * triplet)
        out[1, :, b] = 0.5 * (np.sqrt(3.0) * singlet - triplet)
    return out


def _project(legs):
    """Check both time orders independently, retaining signed cross terms."""
    result = (legs - _exchange(legs)) * 0.5
    wrong = result + _exchange(result)
    no = legs.shape[-2]
    stats = {}
    for label, b in (("2h1p", slice(None, no)), ("2p1h", slice(no, None))):
        z = legs[:, :, b]
        a = result[:, :, b]
        s = z - a
        before = float(np.vdot(z, z))
        after = float(np.vdot(a, a))
        forbidden = float(np.vdot(s, s))
        norm = max(np.finfo(float).tiny, before)
        residual = float(np.linalg.norm(wrong[:, :, b]) / np.sqrt(norm))
        check = abs(before - after - forbidden) / norm
        if not (residual < 1e-11 and check < 1e-11):
            raise ArithmeticError("invalid exchange projection")
        stats[label] = dict(
            weight_before_Ha2=before,
            weight_after_Ha2=after,
            discarded_fraction=forbidden / norm,
            exchange_residual=residual,
            closure_error=check,
        )
    return result, stats


def _map(modes, matrices, inverse=False):
    """Rotate between bare and collective modes separately in every irrep."""
    result = np.empty_like(modes)
    for spin, idx, u in matrices:
        # Keep the last axis in original pair order until *after* exchange.
        block = modes[spin][:, :, idx]
        x = block.reshape(-1, len(idx))
        result[spin][:, :, idx] = (x @ (u.T if inverse else u)).reshape(block.shape)
    return result


def _response(mf, active, bath):
    """Keep both spin modes, all spectators and the RHF exterior."""
    t = perf_counter()
    split = bath is not None
    ce_modes.exterior(mf, bath, 0.75 if split else None, split)
    canonical = 0.0
    if split:
        ce_response._spaces(mf, active)
        mf, labels, canonical = ce_modes.canonical(mf)
    occ, vir, gaps = ce_response._spaces(mf, active)
    no, nv = gaps.shape
    nmo, n = no + nv, active.shape[1]
    na = mf.with_df.get_naoaux()
    size = gaps.size
    if nmo != mf.mol.nao or nmo > 173 or n > 36 or size > 6360:
        raise MemoryError("complete SVP external response only")
    budget = ce_tdhf._budget(size, na, nmo, n) + 8 * (7 * size**2 + 20 * n * nmo * size)
    if budget > 12 * 1024**3:
        raise MemoryError("SVP permutation workspace exceeds 12 GiB")
    eps = np.r_[mf.mo_energy[mf.mo_occ == 2], mf.mo_energy[mf.mo_occ == 0]]
    holes = np.arange(nmo) < no
    ph, source = ce_response._pairs(mf.with_df, occ, vir, active, None)
    plus, minus = ce_tdhf._blocks(mf.with_df, occ, vir, gaps, ph, include_minus=True)
    j, ka, kb = ce_gamma._vertices(mf.with_df, occ, vir, source[:, :, n:], ph)
    del source
    pl = np.zeros(size, dtype=int)
    if split:
        pl = (labels[mf.mo_occ == 2, None] ^ labels[mf.mo_occ == 0]).ravel()
    positions = np.empty((2, nmo, size))
    paired = np.empty((2, n, nmo, size))
    charge = np.zeros_like(paired)
    matrices = []
    blocks = []
    leakage = ce_gamma._check(minus, pl, pl)
    for channel, spin in enumerate(SPINS):
        if channel == 1:
            plus -= 4 * (ph.T @ ph)
        leakage = max(leakage, ce_gamma._check(plus, pl, pl))
        for label in np.unique(pl):
            idx = np.flatnonzero(pl == label)
            take = np.ix_(idx, idx)
            w, p, q, mu, residual = ce_modes.solve(
                plus[take], minus[take], np.empty((0, len(idx))), np.empty((0, 0))
            )
            u, metrics = _isometry(p, q)
            matrices.append((channel, idx, u))
            blocks.append(
                dict(
                    spin=spin,
                    irrep=int(label),
                    n_ph=len(idx),
                    lowest_Ha=float(w.min()),
                    residual=residual,
                    **metrics,
                )
            )
            pos, d, k = ce_gamma._sector_poles(
                p,
                q,
                mu,
                w,
                eps,
                holes,
                j[:, :, idx],
                ka[:, :, idx],
                kb[:, :, idx],
                np.empty((n, nmo, 0)),
            )
            positions[channel][:, idx] = pos.reshape(nmo, -1)
            if channel == 0:
                # In the bare limit Pi(2J,0)=(J-K/2,-sqrt(3) K/2).
                charge[0][:, :, idx] = np.sqrt(2.0) * d.reshape(n, nmo, -1)
                paired[0][:, :, idx] = ((d + k) / np.sqrt(2.0)).reshape(n, nmo, -1)
            else:
                paired[1][:, :, idx] = np.sqrt(1.5) * k.reshape(n, nmo, -1)
    del j, ka, kb, ph, plus, minus
    if any(sum(b["n_ph"] for b in blocks if b["spin"] == s) != size for s in SPINS):
        raise ArithmeticError("lost spin modes")
    lower = float(positions[:, :no].max())
    upper = float(positions[:, no:].min())
    if not lower < upper:
        raise ArithmeticError("lost central gap")
    report = dict(
        nmo=nmo,
        no=no,
        nv=nv,
        canonical_error=canonical,
        estimated_workspace_bytes=budget,
        poles=positions.size,
        gap_Ha=(lower, upper),
        blocks=blocks,
        offblock=leakage,
        build_s=perf_counter() - t,
    )
    factors = {"paired": paired.transpose(1, 0, 2, 3).reshape(n, -1)}
    stats = {}
    for key, x in (("projected", paired), ("charge", charge)):
        raw = _map(x, matrices, inverse=True)
        y, stats[key] = _project(raw.reshape(2, n, nmo, no, nv))
        del raw
        z = _map(y.reshape(x.shape), matrices)
        err = abs(np.vdot(z, z) - np.vdot(y, y)) / max(
            np.vdot(y, y), np.finfo(float).tiny
        )
        if not err < 1e-10:
            raise ArithmeticError("inconsistent mode weight")
        stats[key]["rotation_error"] = float(err)
        factors[key] = z.transpose(1, 0, 2, 3).reshape(n, -1)
        del y, z
    report.update(projection=stats, response_s=perf_counter() - t)
    return positions.ravel(), factors, report, matrices


def _augmented(f, poles, vectors, root):
    """Rebuild star vectors in chunks at the retained roots."""
    roots = np.array(root["energies_Ha"])
    c = np.empty((len(f), len(roots)))
    for k, x in enumerate(roots):
        h = f + (vectors / (x - poles)) @ vectors.T
        c[:, k] = np.linalg.eigh(h)[1][:, k] * np.sqrt(root["residue"][k])
    gram = c.T @ c
    for i in range(0, len(poles), 65536):
        span = slice(i, i + 65536)
        aux = c.T @ vectors[:, span] / (roots[:, None] - poles[span])
        gram += aux @ aux.T
    error = float(np.max(abs(gram - np.eye(len(roots)))))
    if not error < 1e-8:
        raise ArithmeticError("lost augmented metric")
    return error, c / np.sqrt(root["residue"])


def _bounds(energy, c, v, poles, matrices, no, nv):
    """Bound the cost of allowing symmetric excursions inside the resolvent."""
    t = perf_counter()
    tail = (c.T @ v) / (energy[:, None] - poles)
    # A complete basis change and exchange acts independently in each
    # spectator time order. Check the projector in the physical basis.
    shape = (2, len(energy), no + nv, no * nv)
    y = tail.reshape(len(energy), 2, no + nv, no * nv).transpose(1, 0, 2, 3)
    bare = _map(y, matrices, inverse=True).reshape(2, len(energy), no + nv, no, nv)
    outside = 0.5 * (bare + _exchange(bare))
    residual = float(np.linalg.norm(outside - _exchange(outside)))
    if not residual < 1e-10:
        raise ArithmeticError("exchange-complement residual")
    del bare
    rot = (
        _map(outside.reshape(shape), matrices).transpose(1, 0, 2, 3).reshape(tail.shape)
    )
    err = float(np.max(abs(np.einsum("ij,ij->i", tail - rot, rot))))
    if not err < 1e-10:
        raise ArithmeticError("nonorthogonal exchange complement")
    out = ce_pauli_bound.limits(energy, poles, rot, no, nv)
    return dict(
        out, residual=residual, orthogonality_error=err, wall_s=perf_counter() - t
    )


def _endpoint(gas, mf, bath, shells, previous):
    _, c, _, projection = ce_project.project(gas, mf)
    for shell in shells:
        c, _ = ce_multid._expand(mf, c, shell)
    if c.shape[1] != 36:
        raise ValueError("incomplete scalar basis")
    ref = ce_joint._audit(mf, ce_oxygen.AUX)
    if ref["basis_sha256"] != previous["reference"]["basis_sha256"] or not (
        abs(ref["energy_Ha"] - previous["reference"]["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("different scalar reference")
    poles, modes, response, matrices = _response(mf, c, bath)
    print("modes", response["response_s"], flush=True)
    f = c.T @ mf.get_fock() @ c
    results, spaces = {}, {}
    for key, v in modes.items():
        t = perf_counter()
        h, u, info = ce_multid._roots(f, poles, v, *response["gap_Ha"], 12)
        info["augmented_metric_error"], centers = _augmented(f, poles, v, info)
        if key != "paired":
            info["internal_bound"] = _bounds(
                np.array(info["energies_Ha"]),
                centers,
                v,
                poles,
                matrices,
                response["no"],
                response["nv"],
            )
        if key == "paired":
            old = previous["spaces"][key]
            for name, limit in (("energies_Ha", 1e-10), ("residue", 1e-9)):
                if not np.max(abs(np.subtract(info[name], old[name]))) < limit:
                    raise ArithmeticError("changed spin-paired control")
        spaces[key] = dict(
            info, levels_Ha=np.linalg.eigvalsh(h).tolist(), wall_s=perf_counter() - t
        )
        results[key] = h, c @ u
        print(key, spaces[key]["wall_s"], flush=True)
    return results, dict(
        reference=ref, projection=projection, response=response, spaces=spaces
    )


def identity():
    s = ce_spin_screen.identity()
    s.update(
        baseline="e261615820058b9c15c2629bd81c0da0a1ccdec3",
        exchange="Pi G Pi in polar(X) frame",
    )
    for f in (
        BASE,
        __file__,
        ce_spin_screen.__file__,
        ce_pauli_bound.__file__,
        ce_film.__file__,
        ce_film.FACTS,
    ):
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(BASE.parents[2]))] = ce_structure.sha(p)
    return s


def run(db):
    s = identity()
    if len(s["affinity"]) != 2 or set(s["threads"].values()) != {"1"}:
        raise RuntimeError("two CPUs and one thread per worker")
    reference = json.loads(BASE.read_bytes())
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        worker = pool.submit(ce_gwfast.solve, 120)
        shape = ce_angles.geometry("B_dir")
        g, r, _ = ce_joint._initial(shape, ce_screen_vertex.BASIS)
        gas, ref = (ce_joint._reference(x, ce_oxygen.AUX) for x in (g, r))
        del g, r
        ghost, _, _ = ce_oxygen._ghost(gas, ref)
        host, bath, polar = ce_modes.polarize(ref, 0.75, geometry=shape)
        cg = ce_project.project(gas, host)[0]
        fs, _ = ce_fd.higher_f(gas, cg)
        shells = [c for c, _ in ce_multid._channels(gas, cg)] + fs
        orbs, bsp, diag, report = worker.result()
    check = ce_speed.check_ion(report, reference["ion"])
    joined = perf_counter() - t
    print("ground and GW", joined, flush=True)
    load.append(os.getloadavg()[0])
    left, lr = _endpoint(gas, ghost, None, shells, reference["ghost"])
    load.append(os.getloadavg()[0])
    right, rr = _endpoint(gas, host, bath, shells, reference["cluster"])
    obs = ce_vertex.score(report, db)
    studies = dict(
        paterek=ce_efg.read(db), zapadlik=ce_mg.read(db), film=ce_film.read(db)
    )
    bands = {}
    for key, (h, active) in right.items():
        op = h - left[key][0]
        target = np.diag(diag) + ce_project.lift(op, orbs, bsp)
        b = ce_vertex._bands(host, active, orbs, bsp, target)
        b.update(ce_precision.score(b["bands_cm1"], obs, studies))
        b.update(increment_cm1=ce_host._summary(op))
        bands[key] = b
        print(key, b["bands_cm1"][:2], flush=True)
    for key, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        if (
            not np.max(
                abs(
                    np.subtract(bands["paired"][key], reference["bands"]["paired"][key])
                )
            )
            < tol
        ):
            raise ArithmeticError("changed paired observables")
    elapsed = perf_counter() - t
    load.append(os.getloadavg()[0])
    if identity() != s:
        raise RuntimeError("source changed")
    return dict(
        source=s,
        ion=report,
        check_ion=check,
        polarization=polar,
        ghost=lr,
        cluster=rr,
        bands=bands,
        studies=studies,
        load=load,
        load_ok=max(load) < 16,
        through_ground_and_gw_s=joined,
        wall_s=elapsed,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        parent_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_rss_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
