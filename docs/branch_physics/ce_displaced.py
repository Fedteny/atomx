"""Optimize two orthogonal-to-ground CT singlets at each cage displacement.

The protected occupied and virtual frame defines the displaced *constraint*
on the leading pair of the anchored branch and seeds the free branch. All
originally allowed orbital directions, particle angles, real amplitudes and
the differential polarizable bath are variational at each geometry. The
two endpoint optimizations are separate. Their subsequent common-field
nonorthogonal state interaction does not feed back into their orbitals.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigh

from atomx.constants import HARTREE_EV
from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import (
    ce_compensation,
    ce_ct_mix,
    ce_ct_motion,
    ce_ct_states,
    ce_ct_transport,
    ce_ct_vib,
    ce_defect,
    ce_environment,
    ce_joint,
    ce_mobile,
    ce_orbital,
    ce_structure,
    ce_valence,
)

POINTS = tuple(t for s in ce_ct_vib.STEPS for t in (-s, s)) + (0.0,)
BASE = "2b82de97ec86b8a2bb89740fc917a916b502a4be"
ROOT = ce_ct_states.ROOT


def overlap(s, left, right):
    """Signed overlap of normalized spin singlets across different AO frames."""
    a, ia, wa = ce_ct_mix._natural(*left)
    b, ib, wb = ce_ct_mix._natural(*right)
    t = a.T @ s @ b
    if not np.isrealobj(t) or len(ia[0]) != len(ib[0]):
        raise ValueError("incompatible singlets")
    pair = np.zeros((2, 2))
    for i, bra in enumerate(ia):
        for j, ket in enumerate(ib):
            pair[int(i > 0), int(j > 0)] += (
                wa[i] * wb[j] * np.linalg.det(t[np.ix_(bra, ket)])
            )
    # Same-spin and opposite-spin promotions, with the 1/sqrt(2) on each side.
    return float(pair[1, 1] * pair[0, 0] + pair[1, 0] * pair[0, 1])


def _frame(s, f, g, v, state):
    """Invert the positive-diagonal Cholesky graph of the transported seed."""
    o, p, c = state
    k = p.shape[1]
    b = g.T @ s @ o
    if not (np.linalg.norm(np.tril(b, -1)) < 1e-9 and np.min(np.diag(b)) > 0):
        raise ValueError("incompatible occupied graph gauge")
    q = np.linalg.qr(v.T @ s @ p, mode="complete")[0]
    r = v @ q[:, k:]
    ev, u = eigh(r.T @ f @ r)
    r = r @ u
    a = np.linalg.solve(b.T, (r.T @ s @ o).T).T
    if not (
        np.linalg.norm((g + r @ a) @ ce_orbital._oriented(a) - o) < 1e-9
        and np.linalg.norm(c) ** 2 > 0
        and np.linalg.norm(g.T @ s @ p) < 1e-9
    ):
        raise ArithmeticError("cannot reconstruct transported singlet")
    return r, a, ev


class _Seed(ce_orbital._Chart):
    """Restore the existing chart without rediagonalizing a displaced TDHF mode."""

    def __init__(self, env, state, anchored):
        self.o, self.s, self.f = env.g, env.s, env.f
        self.position, self.z, self.bath = env.position, env.z, env.bath
        self.ref, self.reference_exchange = env.ref, env.exchange
        o, self.p, self.x0 = state
        self.r, a, ev = _frame(self.s, self.f, self.o, env.v, state)
        if anchored:
            if not (
                np.linalg.norm(a[:, 0]) < 1e-9
                and self.x0[0, 0] > 0
                and np.linalg.norm(self.x0[1:, 0]) + np.linalg.norm(self.x0[0, 1:])
                < 1e-9
            ):
                raise ValueError("changed leading pair")
            eo = np.diag(self.o[:, 1:].T @ self.f @ self.o[:, 1:])
            ep = np.diag(self.p[:, 1:].T @ self.f @ self.p[:, 1:])
            self.oz = 1 / np.sqrt(4 * (ev[:, None] - eo))
            self.cx = 1 / np.sqrt(2 * (ep - eo[:, None]))
            self.initial = np.r_[
                (a[:, 1:] / self.oz).ravel(),
                (self.x0[1:, 1:] / self.x0[0, 0] / self.cx).ravel(),
            ]
        else:
            self.origin = (o, self.x0, a, ce_orbital._oriented(a))

    def chart(self, anchored):
        if anchored:
            return ce_mobile._Mobile(self, self.initial)
        seed = SimpleNamespace(core=self, p=self.p, unpack=lambda x: self.origin)
        return ce_ct_motion._Free(self, seed, None)


def _state(chart, x):
    o, c, _, _ = chart.unpack(x)
    return o, chart.p, c


def _stationary(env, state, anchored):
    """Use a scaled Anderson root solve to avoid subtracting stationary energies."""
    start = perf_counter()
    chart = _Seed(env, state, anchored).chart(anchored)
    x = chart.start
    initial = overlap(env.s, state, _state(chart, x))
    if not abs(initial - 1) < 1e-9:
        raise ArithmeticError("seed or determinant phase changed")
    xs, gs = [], []
    branch = 1.0
    for step in range(240):
        e, g = chart.value(x)
        if step == 0:
            frozen = e
        current = _state(chart, x)
        ov = overlap(env.s, state, current)
        branch = min(branch, ov)
        if not (e > 0 and ov > np.sqrt(0.5)):
            raise ArithmeticError("lost CT branch")
        if max(chart.orbital, chart.particle) < 5e-10 and chart.coefficient < 5e-11:
            break
        xs, gs = (xs + [x])[-48:], (gs + [g])[-48:]
        dx, dg = np.diff(xs, axis=0), np.diff(gs, axis=0)
        fit = np.linalg.lstsq(dg.T, g, rcond=None)[0]
        x = x - g - fit @ (dx - dg)
    else:
        raise ArithmeticError(
            f"unconverged displaced singlet {chart.orbital} {chart.particle} {chart.coefficient}"
        )
    if not e <= frozen + 1e-10:
        raise ArithmeticError("higher stationary endpoint")
    _, mu = chart.observe(x)
    o, p, c = current
    deep = env.deep.T @ env.s @ o @ c
    return current, dict(
        anchored=anchored,
        steps=step + 1,
        orbital_Ha=chart.orbital,
        particle_Ha=chart.particle,
        coefficient_Ha=chart.coefficient,
        mapped_energy_Ha=frozen,
        energy_Ha=e,
        relaxation_eV=(e - frozen) * HARTREE_EV,
        dipole_au=mu.tolist(),
        bath_Ha=chart.pol,
        core_hole_norm=float(np.linalg.norm(deep)),
        min_seed_overlap=branch,
        final_overlap=ov,
        wall_s=perf_counter() - start,
    )


def _case(folder, destination, idx):
    from pyscf import gto

    t, cpu = perf_counter(), process_time()
    tag, slot = divmod(idx, len(POINTS))
    q = POINTS[slot]
    row = json.loads((folder / "ct_states.json").read_bytes())["results"][tag]
    old = json.loads((folder / "ct_transport.json").read_bytes())["results"][tag]
    path = folder / f"ct{tag}.npz"
    if not (
        row["constrained"] == old["constrained"] == bool(tag)
        and ce_structure.sha(path) == row["sha256"]
    ):
        raise ValueError("changed orbital parent")
    with np.load(path) as f:
        origin, _ = ce_ct_transport._central(f)
        src = {
            k: f[k]
            for k in (
                "s",
                "ground",
                "vir",
                "occ",
                "particles",
                "amplitudes",
                "coordinates_bohr",
            )
        }
    data = json.loads(ce_defect.FILE.read_bytes())
    if tag:
        data = ce_valence.checked(
            json.loads(Path(ce_valence.__file__).with_suffix(".json").read_bytes())
        )
    shape, site = ce_defect.lattice(data, "octahedral")
    index = site["site_index"]
    _, mol, _ = ce_compensation.region(shape, index, "Mg", "def2-svp")
    if not np.allclose(mol.atom_coords(), src["coordinates_bohr"], atol=1e-12, rtol=0):
        raise ValueError("different center")
    cell, sites, charges, excluded = shape[:4]
    lattice = ewald(
        [cell] * 3,
        sites,
        charges,
        np.vstack((np.zeros(3), excluded)),
        *ce_environment._EWALD,
    )
    trial = ce_ct_vib._shift(shape, q)
    g, v = src["ground"], src["vir"]
    mf, bath, info = ce_ct_vib._reference(trial, index, lattice, 2 * g @ g.T)
    audit = ce_joint._audit(mf, ce_joint.AUXILIARIES[1])
    ref = row["environment"]["stationary"]
    if q:
        baseline = old["checks"][slot // 2]["points"][slot % 2]
        if baseline["q_bohr"] != q:
            raise ValueError("changed displacement")
        ref = baseline["ground"]
    if not (
        audit["basis_sha256"] == ref["basis_sha256"]
        and audit["electrons"] == 106
        and audit["nao"] == 181
        and audit["naux"] == 1166
        and info["oxygen_count"] == 162
        and abs(audit["energy_Ha"] - ref["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("changed ground")
    n = g.shape[1]
    cross = gto.intor_cross("int1e_ovlp", mf.mol, mol)
    o, w = mf.mo_coeff[:, :n], mf.mo_coeff[:, n:]
    fock = mf.get_fock()
    target, levels = ce_ct_transport._deep(o.T @ fock @ o)
    u, pc, qc = ce_ct_transport.protect(o.T @ cross @ g, target, origin)
    r, vc = ce_ct_vib._polar(w.T @ cross @ v)
    deep = o @ target[:, :8]
    o, w = o @ u, w @ r
    mapper = (o @ g.T + w @ v.T) @ src["s"]
    z, workspace = ce_orbital._factor(mf)
    env = SimpleNamespace(
        g=o,
        v=w,
        deep=deep,
        f=fock,
        s=mf.get_ovlp(),
        z=z,
        bath=bath,
        position=mf.mol.intor_symmetric("int1e_r", comp=3),
        ref=2 * o @ o.T,
        exchange=ce_orbital._gram(z @ o),
    )
    ground_s = perf_counter() - t
    print("ground", idx, q, ground_s, flush=True)
    states, points = [], []
    for j in range(2):
        seed = (
            mapper @ src["occ"][j],
            mapper @ src["particles"][j],
            src["amplitudes"][j],
        )
        state, diag = _stationary(env, seed, j == 0)
        print(
            "endpoint",
            idx,
            j,
            diag["steps"],
            diag["relaxation_eV"],
            diag["wall_s"],
            flush=True,
        )
        states.append(state)
        points.append(diag)
    b, h, field, singles = ce_ct_mix.matrices(
        env.s, mf.get_hcore(), z, bath, o, w, states
    )
    ham, source = ce_ct_mix.common(b, h, field)
    energies = h.diagonal() - 0.5 * np.sum(field**2, axis=2).diagonal()
    mu = np.sqrt(2) * np.einsum("aiv,siv->sa", o.T @ env.position @ w, singles)
    if not (
        np.linalg.norm(energies - [x["energy_Ha"] for x in points]) < 1e-9
        and np.linalg.norm(mu - [x["dipole_au"] for x in points]) < 1e-9
    ):
        raise ArithmeticError("NOCI diagonal or transition mismatch")
    file = destination / f"states{idx}.npz"
    with file.open("xb") as stream:
        np.savez(
            stream,
            s=env.s,
            cross=cross,
            mapper=mapper,
            occ=np.stack([x[0] for x in states]),
            particles=np.stack([x[1] for x in states]),
            amplitudes=np.stack([x[2] for x in states]),
        )
    out = dict(
        index=idx,
        constrained=bool(tag),
        q_bohr=q,
        sha256=ce_structure.sha(file),
        core_boundary_Ha=levels[7:9].tolist(),
        frame_min_cos2=[pc, qc, vc],
        ground=audit,
        polarization=info,
        ground_s=ground_s,
        workspace_bytes=workspace,
        endpoints=points,
        metric=b.tolist(),
        frozen_Ha=h.tolist(),
        ensemble_Ha=ham.tolist(),
        ensemble_norm=float(np.linalg.norm(source)),
        mu_au=mu.tolist(),
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    ce_structure.dump(destination / f"row{idx}.json", out)
    return out


def source(folder):
    p = Path(__file__).resolve()
    states = json.loads((folder / "ct_states.json").read_bytes())
    src = json.loads(json.dumps(ce_ct_states.source()))
    # The recorded center used a separate two-core allocation.
    parent = states["source"]
    if not (
        len(parent["affinity"]) == 2
        and parent == dict(src, affinity=parent["affinity"])
    ):
        raise ValueError("changed stationary reference")
    src["baseline"] = BASE
    src["sha256"][str(p.relative_to(ROOT))] = ce_structure.sha(p)
    src["sha256"].update(ce_ct_transport.source(folder))
    for k in ("states", "mix", "vib", "quad", "transport"):
        name = f"ct_{k}.json"
        archive = p.with_name("ce_" + name)
        if ce_structure.sha(folder / name) != ce_structure.sha(archive):
            raise ValueError("different spectroscopy parent")
        src["sha256"][str(archive.relative_to(ROOT))] = ce_structure.sha(archive)
    for file, digest in src["sha256"].items():
        if ce_structure.sha(ROOT / file) != digest:
            raise ValueError("changed calculation input")
    return src


def run(folder, destination):
    start, cpu = perf_counter(), os.times()
    src = source(folder)
    if len(src["affinity"]) != 4 or set(src["threads"].values()) != {"1"}:
        raise ValueError("use four cores with serial kernels")
    load = [os.getloadavg()[0]]
    destination.mkdir()
    ce_structure.dump(destination / "source.json", src)
    order = [i + len(POINTS) * j for i in range(len(POINTS)) for j in range(2)]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        list(pool.map(_case, [folder] * len(order), [destination] * len(order), order))
    if src != source(folder):
        raise RuntimeError("source changed")
    load.append(os.getloadavg()[0])
    return dict(
        source=src,
        load=load,
        wall_s=perf_counter() - start,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    target = Path(sys.argv[2])
    ce_structure.dump(target / "timing.json", run(Path(sys.argv[1]), target))
