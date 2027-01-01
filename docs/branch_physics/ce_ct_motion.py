"""Release the leading hole, particle and cross amplitudes of a neutral singlet.

Every particle stays in the ground virtual space. All optimized determinants
are orthogonal to the ground even when every occupied orbital moves. The
initial transition density defines the overlap reference only. No penalty
or fitted energy enters the Hamiltonian. Units are Hartree unless labelled.
"""

import json
import multiprocessing
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize

from atomx.constants import HARTREE_CM1, HARTREE_EV
from docs.branch_physics import (
    ce_bright,
    ce_defect,
    ce_mobile,
    ce_orbital,
    ce_response_block,
    ce_structure,
    ce_tdhf,
)
from scripts.experimental_sources import ce_mg as lab


class _Free(ce_mobile._Mobile):
    """Graph coordinates for all holes, angles for all particles, dense X."""

    def __init__(self, model, mobile, x):
        self.core = copy(model)
        self.o, self.p0, self.s = model.o, model.p, model.s
        _, c, a, _ = mobile.unpack(x)
        # Rotate C and P together to make the particle-density eigenbasis
        # diagonal when estimating the new chart Hessian. This is a gauge.
        rotation = np.linalg.svd(c, full_matrices=False)[2].T
        p = mobile.p @ rotation
        c = c @ rotation
        self.frame = np.column_stack((p, mobile.core.r))
        self.k = self.p0.shape[1]
        self.steps = 0
        self.cache = None
        # Recentering only the particle chart leaves old O and X unchanged.
        if a.shape[1] == len(self.o.T) - 1:
            a = np.column_stack((np.zeros(len(a)), a))
        fp = p.T @ model.f @ p
        eo = np.diag(self.o.T @ model.f @ self.o)
        ev = np.diag(mobile.core.r.T @ model.f @ mobile.core.r)
        self.oz = 1 / np.sqrt(4 * (ev[:, None] - eo))
        self.cx = 1 / np.sqrt(2 * (np.diag(fp) - eo[:, None]))
        av = a @ ce_orbital._oriented(a)
        self.scale = []
        for j in range(self.k):
            h = 4 * (av * (fp[j, j] - eo)) @ av.T
            h += np.diag(2 * (ev[:, None] - eo) @ (c[:, j] ** 2))
            self.scale.append(np.linalg.inv(np.linalg.cholesky(h)).T)
        self.scale = np.array(self.scale)
        self.offset = a.size + c.size
        self.start = np.r_[
            (a / self.oz).ravel(), (c / self.cx).ravel(), np.zeros(self.k * len(ev))
        ]

    def unpack(self, x):
        core = self.core
        n, k = self.frame.shape[1], self.k
        g = np.zeros((n, n))
        g[k:, :k] = np.einsum("kij,kj->ik", self.scale, x[self.offset :].reshape(k, -1))
        g[:k, k:] = -g[k:, :k].T
        self.generator = g
        w = self.frame @ expm(g)
        self.p = core.p = w[:, :k]
        core.r = w[:, k:]
        a = x[: self.oz.size].reshape(self.oz.shape) * self.oz
        m = ce_orbital._oriented(a)
        o = (self.o + core.r @ a) @ m
        c = x[self.oz.size : self.offset].reshape(self.cx.shape) * self.cx
        self.norm = np.linalg.norm(c)
        if not self.norm > 0:
            raise ValueError("zero singlet")
        return o, c / self.norm, a, m

    def value(self, x):
        if self.cache is not None and np.array_equal(self.cache, x):
            return self.energy, self.grad.copy()
        core = self.core
        o, c, a, m = self.unpack(x)
        core.up = core.z @ self.p
        core.pp = np.einsum("iaj,ik->akj", core.up, self.p)
        self.energy, go, gc, self.pol = core._fields(o, c)
        gp = self._particle_gradient(o, c)
        gr = go @ (a @ m).T
        gb = core.r.T @ gp - gr.T @ self.p
        self.particle = float(np.linalg.norm(gb))
        ge = self.frame.T @ np.column_stack((gp, gr))
        dk = expm_frechet(self.generator.T, ge, compute_expm=False)
        db = dk[self.k :, : self.k] - dk[: self.k, self.k :].T
        angles = np.einsum("kij,ik->kj", self.scale, db)
        u, v = o.T @ go, core.r.T @ go
        ga = ce_orbital._pullback(u, v, a, m)
        gc -= np.vdot(c, gc) * c
        self.orbital = float(
            np.linalg.norm(np.vstack((self.o.T @ go - m @ u, v - a @ m @ u)))
        )
        self.coefficient = float(np.linalg.norm(gc) * 0.5)
        self.grad = np.r_[
            (ga * self.oz).ravel(), (gc * self.cx / self.norm).ravel(), angles.ravel()
        ]
        self.cache = x.copy()
        self.steps += 1
        return self.energy, self.grad.copy()

    def singles(self, x, vir):
        """Signed coefficients of the excited wavefunction in ground singles."""
        o, c, _, _ = self.unpack(x)
        b = self.o.T @ self.s @ o
        return (
            np.linalg.det(b) ** 2 * np.linalg.solve(b.T, c) @ (self.p.T @ self.s @ vir)
        )

    def diagnostics(self, x, vir, proj, span):
        overlap, mu = self.observe(x)
        t = self.singles(x, vir)
        hole, v, _ = proj
        ct = float(np.linalg.norm(hole @ t @ v[:, :7]) ** 2 / np.linalg.norm(t) ** 2)
        return dict(
            fidelity=overlap**2,
            oxygen_p_to_4f=ct,
            singles_weight=float(np.vdot(t, t)),
            ct_singles_weight=float(np.linalg.norm(span.T @ t.ravel()) ** 2),
            oscillator_strength=float(2 * self.energy / 3 * (mu @ mu)),
            transition_dipole_au=mu.tolist(),
        )


def _status(path, converged):
    if not converged:
        return "unresolved"
    if any(
        x["oxygen_p_to_4f"] < ce_bright._CT_MAJORITY
        or x["oscillator_strength"] <= ce_bright._F_FLOOR
        for x in path
    ):
        return "lost CT character or brightness"
    if min(x["fidelity"] for x in path) <= 0.5:
        return "distinct bright CT stationary point"
    return "tracked bright CT stationary point"


def release(model, mobile, x, vir, proj, span):
    t = perf_counter()
    path = []
    steps = 0
    stages = []
    free = _Free(model, mobile, x)

    def track(y):
        val, _ = free.value(y)
        if not val > 0:
            raise ArithmeticError("nonpositive excitation energy")
        info = free.diagnostics(y, vir, proj, span)
        path.append(
            dict(
                info,
                energy_eV=val * HARTREE_EV,
                orbital_Ha=free.orbital,
                particle_Ha=free.particle,
                coefficient_Ha=free.coefficient,
            )
        )
        if len(path) % 40 == 1:
            print(
                "progress",
                len(path),
                val * HARTREE_EV,
                info["fidelity"],
                info["ct_singles_weight"],
                free.orbital,
                free.particle,
                free.coefficient,
                flush=True,
            )

    start = free.start
    track(start)
    if abs(free.energy - mobile.energy) > 1e-10:
        raise ArithmeticError("failed stationary embedding")
    # Rebuild particle rotation coordinates after large displacements.
    # No occupied, virtual or configuration direction is deleted.
    for nstep in (48, 150):
        result = minimize(
            free.value,
            start,
            jac=True,
            callback=track,
            method="L-BFGS-B",
            options=dict(maxiter=nstep, maxcor=35, ftol=1e-14, gtol=1e-10),
        )
        root = result.x
        track(root)
        end = path[-1]
        steps += free.steps
        stages.append(
            dict(
                iterations=result.nit,
                calls=free.steps,
                message=str(result.message),
                energy_eV=end["energy_eV"],
            )
        )
        updated = _Free(model, free, root)
        free = updated
        start = free.start
        track(start)
        if not (
            abs(path[-1]["energy_eV"] - end["energy_eV"]) < 1e-9
            and np.linalg.norm(
                np.subtract(
                    path[-1]["transition_dipole_au"], end["transition_dipole_au"]
                )
            )
            < 1e-10
        ):
            raise ArithmeticError("particle recentering changed the state")
    root = start
    xs, gs = [], []
    converged = False
    for _ in range(180):
        val, g = free.value(root)
        track(root)
        if free.orbital < 1e-8 and free.particle < 1e-8 and free.coefficient < 1e-9:
            converged = True
            break
        xs = (xs + [root])[-48:]
        gs = (gs + [g])[-48:]
        dx, dg = np.diff(xs, axis=0), np.diff(gs, axis=0)
        fit = np.linalg.lstsq(dg.T, g, rcond=None)[0]
        root = root - g - fit @ (dx - dg)
    final = path[-1]
    if not converged:
        print("unresolved", final, flush=True)
    else:
        print("stationary", final, flush=True)
    out = dict(
        status=_status(path, converged),
        first=path[0],
        last=final,
        first_lost_step=next(
            (i for i, r in enumerate(path) if r["fidelity"] <= 0.5), None
        ),
        minimum_fidelity=min(q["fidelity"] for q in path),
        minimum_ct_singles_weight=min(q["ct_singles_weight"] for q in path),
        minimum_ct_fraction=min(q["oxygen_p_to_4f"] for q in path),
        minimum_f=min(q["oscillator_strength"] for q in path),
        stages=stages,
        observations=len(path),
        calls=steps + free.steps,
        elapsed_s=perf_counter() - t,
    )
    if converged:
        o, c, _, _ = free.unpack(root)
        frame = np.column_stack((o, free.p))
        defect = float(
            np.linalg.norm(frame.T @ model.s @ frame - np.eye(frame.shape[1]))
        )
        ground = float(np.linalg.norm(model.o.T @ model.s @ free.p))
        if not (
            defect < 1e-9
            and ground < 1e-9
            and final["energy_eV"] <= path[0]["energy_eV"] + 1e-8
        ):
            raise ArithmeticError("metric, exclusion or energy failed")
        out.update(
            metric=defect,
            ground_exclusion=ground,
            singular_values=np.linalg.svd(c, compute_uv=False).tolist(),
            bath_Ha=free.pol,
            stability="full Hessian not tested",
        )
    return out


def _span(p, lines):
    """Ground singles of the CT-classified X+Y vectors, not TDHF probabilities."""
    indices = []
    for line in lines:
        if line["oxygen_p_to_4f"] >= ce_bright._CT_MAJORITY:
            lo = line["first_root"] - 1
            indices.extend(range(lo, lo + line["multiplicity"]))
    if not indices:
        raise ArithmeticError("no CT span")
    q, r = np.linalg.qr(p[:, indices], mode="reduced")
    if np.linalg.svd(r, compute_uv=False)[-1] < 1e-10:
        raise ArithmeticError("singular CT span")
    return q


def _response(mf, active, bath):
    """Use the same blocked solver and retain all 96 vectors for projection."""
    t = perf_counter()
    if not mf.ce_fixed_bath or bath is None or active.shape != (mf.mol.nao, 12):
        raise ValueError("need a stationary bath and 4f+5d spaces")
    occ, vir, gaps, ph, _, _ = ce_tdhf._pairs(mf, active, bath)
    plus, minus = ce_response_block.blocks(mf.with_df, occ, vir, gaps, ph)
    w, p, check = ce_response_block.modes(plus, minus, 96)
    mu = (occ.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ vir).reshape(3, -1)
    proj = ce_bright._projectors(mf, active, occ, vir)
    r = ce_bright._lines(w, p, mu, proj, (4 / 3) * np.sum((mu @ minus) * mu))
    line = r["first_bright_ct"]
    if line is None or line["multiplicity"] != 1:
        raise ArithmeticError("no isolated bright CT")
    d = p[:, line["first_root"] - 1].reshape(gaps.shape)
    q = _span(p, r["lines"])
    r.update(check, wall_s=perf_counter() - t)
    return occ, vir, d, r, q


def _source():
    data = ce_mobile.source()
    root = Path(__file__).resolve().parents[2]
    for p in (
        __file__,
        Path(ce_mobile.__file__).with_suffix(".json"),
        lab.__file__,
        lab.FACTS,
    ):
        q = Path(p).resolve()
        data["sha256"][str(q.relative_to(root))] = ce_structure.sha(q)
    data.update(
        baseline="727b75bc568120ea5482e6e3fab5bdb4510ff8c0",
        geometry_case="octahedral Mg, free and constrained first-shell bond valences",
        oxygen_basis="def2-svp",
        pairs=3,
    )
    return data


def _case(bvs):
    t, cpu = perf_counter(), process_time()
    ref = json.loads(Path(ce_mobile.__file__).with_suffix(".json").read_bytes())
    row = ref["results"][int(bvs)]
    mf, active, bath, info = ce_defect.solve("octahedral", constrained=bvs)
    print("ground", bvs, perf_counter() - t, flush=True)
    o, v, d, r, q = _response(mf, active, bath)
    line = r["first_bright_ct"]
    if (
        row["constrained"] != bvs
        or r["n_roots"] != row["roots"]
        or line["first_root"] != row["bright"]["first_root"]
        or abs(line["energy_eV"] - row["bright"]["energy_eV"]) > 1e-8
        or np.max(abs(np.subtract(line["f_tensor"], row["bright"]["f_tensor"]))) > 1e-9
    ):
        raise ArithmeticError("TDHF bright branch changed")
    print("response", bvs, line["energy_eV"], perf_counter() - t, flush=True)
    model = ce_orbital._Chart(mf, o, v, d, bath, 3)
    x, _ = ce_mobile._locked(model)
    mobile = ce_mobile._Mobile(model, x)
    root = ce_mobile._stationary(mobile)
    overlap, mu = mobile.observe(root)
    old = row["result"]
    if not (
        abs(mobile.energy * HARTREE_EV - old["energy_eV"]) < 1e-8
        and abs(overlap - old["initial_final_overlap"]) < 1e-8
        and abs(2 * mobile.energy * (mu @ mu) / 3 - old["oscillator_strength"]) < 1e-10
    ):
        raise ArithmeticError("failed mobile particle comparison")
    print("mobile", bvs, mobile.energy * HARTREE_EV, perf_counter() - t, flush=True)
    before = perf_counter() - t
    # Rotate each ground singles matrix from canonical holes to model.o.
    span = (
        ((model.o.T @ model.s @ o) @ q.T.reshape(-1, o.shape[1], v.shape[1]))
        .reshape(q.shape[1], -1)
        .T
    )
    if np.linalg.norm(span.T @ span - np.eye(span.shape[1])) > 1e-9:
        raise ArithmeticError("ground singles projection changed metric")
    record = release(
        model, mobile, root, v, ce_bright._projectors(mf, active, model.o, v), span
    )
    return dict(
        constrained=bvs,
        environment=info,
        bright=line,
        n_roots=r["n_roots"],
        response_s=r["wall_s"],
        response_residual_Ha=r["residual_Ha"],
        response_metric_error=r["metric_error"],
        through_anchor_s=before,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        release=record,
        ct_span_size=q.shape[1],
    )


def run(db):
    src = _source()
    if len(src["affinity"]) != 2 or set(src["threads"].values()) != {"1"}:
        raise RuntimeError("pin two CPUs with single-threaded libraries")
    t, cpu = perf_counter(), os.times()
    load = [os.getloadavg()[0]]
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(_case, [False, True]))
    obs = lab.read(db)["ct"]
    edge = 1e7 / obs["nm"] * HARTREE_EV / HARTREE_CM1
    if _source() != src:
        raise RuntimeError("source changed during calculation")
    load.append(os.getloadavg()[0])
    return dict(
        source=src,
        results=results,
        observation=obs,
        onset_eV=edge,
        wall_s=perf_counter() - t,
        cpu_with_children_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[2], run(sys.argv[1]))
