"""Release the nonanchor particles of an orthogonal singlet CT model.

All columns except the leading bright NTO pair move. Within ground-state
virtuals, exp(K) rotates the other particles into their complement. The
same rotation carries every spectator's virtual component. Hole and
coefficient coordinates retain the graph and normalization of ce_orbital.
This is a restricted real singlet ansatz, not a global minimum guarantee.
"""

from __future__ import annotations

import os
import resource
from copy import copy
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize

from atomx.constants import HARTREE_EV
from docs.branch_physics import (
    ce_bath,
    ce_defect,
    ce_orbital,
    ce_response_block,
    ce_structure,
    ce_variational,
)


def _blocked(model):
    """Only the first two promotions, forbidding the third particle to spectators."""
    if model.p.shape[1] != 3:
        raise ValueError("three particle reference required")
    small = copy(model)
    small.p = model.p[:, :2]
    small.up = model.up[:, :, :2]
    small.pp = model.pp[:, :2, :2]
    small.x0 = model.x0[:, :2] / np.linalg.norm(model.x0[:, :2])
    small.cx = model.cx[:, :1]
    small.initial = np.r_[
        np.zeros(small.oz.size), (small.x0[1:, 1:] / small.x0[0, 0] / small.cx).ravel()
    ]
    small.steps = 0
    small.cache = None
    return small


class _Mobile:
    def __init__(self, model, start):
        self.core = copy(model)
        self.o, self.p0, self.s = model.o, model.p, model.s
        self.frame = np.column_stack((self.p0[:, 1:], model.r))
        self.k = self.p0.shape[1] - 1
        self.offset = len(model.initial)
        self.initial = np.r_[model.initial, np.zeros(model.r.shape[1] * self.k)]
        self.start = np.r_[start, self.initial[self.offset :]]
        self.steps = 0
        self.lowest = 1.0
        self.cache = None
        # Positive fixed scale from the rotation costs in the *initial*
        # occupied and particle blocks. Does not modify the Hamiltonian.
        _, c, a, m = model.unpack(start)
        f = model.f
        av = a @ m
        eo = np.diag(self.o[:, 1:].T @ f @ self.o[:, 1:])
        ev = np.diag(model.r.T @ f @ model.r)
        self.scale = []
        for j in range(1, self.k + 1):
            ep = self.p0[:, j] @ f @ self.p0[:, j]
            h = 4 * (av * (ep - eo)) @ av.T
            h += np.diag(2 * (ev[:, None] - eo) @ (c[1:, j] ** 2))
            self.scale.append(np.linalg.inv(np.linalg.cholesky(h)).T)
        self.scale = np.array(self.scale)

    def unpack(self, x):
        n, k = self.frame.shape[1], self.k
        angles = x[self.offset :].reshape(k, -1)
        g = np.zeros((n, n))
        g[k:, :k] = np.einsum("kij,kj->ik", self.scale, angles)
        g[:k, k:] = -g[k:, :k].T
        w = self.frame @ expm(g)
        self.generator = g
        self.p = np.column_stack((self.p0[:, 0], w[:, :k]))
        self.core.p, self.core.r = self.p, w[:, k:]
        return self.core.unpack(x[: self.offset])

    def _particle_gradient(self, o, c):
        """Derivative on P at fixed O and X, including the differential bath."""
        from pyscf import lib

        core, p = self.core, self.p
        y, pc = o @ c, p @ c.T
        d0 = 2 * o @ o.T - core.ref
        up = core.up
        uy = core.z @ y
        # Apply G(D0) to just the active particles.
        charge = np.einsum("iaj,ij->a", core.z, d0)
        fp = core.f @ p + np.einsum("iaj,a->ij", up, charge)
        fp -= 0.5 * np.einsum("iaj,ajk->ik", core.z, d0 @ up.transpose(1, 0, 2))
        if core.bath is not None:
            source = core.bath @ ce_bath._pair(d0 + pc @ pc.T - y @ y.T)
            fp -= lib.unpack_tril(core.bath.T @ source) @ p
        tr = np.einsum("iaj,ij->a", up, y)
        yy = np.einsum("iaj,ik->akj", uy, y)
        w = 2 * np.einsum("iaj,a->ij", uy, tr) - np.einsum("iaj,ajk->ik", up, yy)
        return 2 * (fp @ (c.T @ c) + w)

    def value(self, x):
        if self.cache is not None and np.array_equal(self.cache, x):
            return self.energy, self.grad.copy()
        core = self.core
        o, c, a, m = self.unpack(x)
        core.up = core.z @ self.p
        core.pp = np.einsum("iaj,ik->akj", core.up, self.p)
        self.energy, go, gc, self.pol = core._fields(o, c)
        gp = self._particle_gradient(o, c)[:, 1:]
        go = go[:, 1:]
        am = a @ m
        # The same angle rotates both P and R. Omitting the second term
        # gives a nonstationary result when occupied spectators have moved.
        gr = go @ am.T
        gb = core.r.T @ gp - gr.T @ self.p[:, 1:]
        self.particle = float(np.linalg.norm(gb))
        ge = self.frame.T @ np.column_stack((gp, gr))
        dk = expm_frechet(self.generator.T, ge, compute_expm=False)
        db = dk[self.k :, : self.k] - dk[: self.k, self.k :].T
        angles = np.einsum("kij,ik->kj", self.scale, db)
        u, v = o[:, 1:].T @ go, core.r.T @ go
        ga = ce_orbital._pullback(u, v, a, m)
        gc[0, 1:] = 0
        gc[1:, 0] = 0
        gc -= np.vdot(c, gc) * c
        self.orbital = float(
            np.linalg.norm(np.vstack((self.o[:, 1:].T @ go - m @ u, v - am @ u)))
        )
        self.coefficient = float(np.linalg.norm(gc) * 0.5)
        self.grad = np.r_[
            (ga * core.oz).ravel(),
            (gc[1:, 1:] * c[0, 0] * core.cx).ravel(),
            angles.ravel(),
        ]
        self.cache = x.copy()
        self.steps += 1
        return self.energy, self.grad.copy()

    def observe(self, x):
        o, c, _, _ = self.unpack(x)
        b = self.o.T @ self.s @ o
        weight = np.linalg.det(b) ** 2
        # Each overlap of two promoted determinants also contains the
        # cross-particle overlap. Mixed-spin terms vanish by O_ref^T S P=0.
        cross = self.p0.T @ self.s @ self.p
        overlap = weight * np.vdot(c, np.linalg.solve(b, self.core.x0) @ cross)
        bra = self.o @ np.linalg.inv(b).T
        dipole = (
            np.sqrt(2.0)
            * weight
            * np.einsum("aij,ij->a", bra.T @ self.core.position @ self.p, c)
        )
        return float(overlap), dipole

    def track(self, x):
        fidelity = self.observe(x)[0] ** 2
        if fidelity <= 0.5:
            raise ArithmeticError("lost the anchored bright singlet")
        self.lowest = min(self.lowest, fidelity)


def _stationary(model):
    """Minimize, then polish small residuals with an Anderson iteration."""
    model.track(model.start)
    result = minimize(
        model.value,
        model.start,
        jac=True,
        callback=model.track,
        method="L-BFGS-B",
        options=dict(maxiter=85, ftol=1e-14, gtol=1e-10, maxcor=24),
    )
    x = result.x
    xs, gs = [], []
    for _ in range(65):
        e, g = model.value(x)
        model.track(x)
        if (
            model.orbital < 1e-8
            and model.coefficient < 1e-9
            and model.particle < 1e-8
            and e > 0
        ):
            return x
        xs = (xs + [x])[-20:]
        gs = (gs + [g])[-20:]
        dx, dg = np.diff(xs, axis=0), np.diff(gs, axis=0)
        fit = np.linalg.lstsq(dg.T, g, rcond=None)[0]
        x = x - g - fit @ (dx - dg)
    raise ArithmeticError(
        f"residuals {model.orbital:.3g} {model.coefficient:.3g} {model.particle:.3g}"
    )


def _locked(model):
    t = perf_counter()
    x, fidelity = ce_orbital._stationary(model)
    overlap, mu = model.observe(x)
    if not 0 < model.energy <= model.value(model.initial)[0] + 1e-8:
        raise ArithmeticError("invalid stationary energy")
    model.value(x)
    return x, dict(
        energy_eV=model.energy * HARTREE_EV,
        gradient_Ha=model.orbital,
        coefficient_gradient_Ha=model.coefficient,
        initial_final_overlap=overlap,
        min_fidelity=fidelity,
        oscillator_strength=float(2 * model.energy / 3 * (mu @ mu)),
        wall_s=perf_counter() - t,
    )


def evaluate(mf, occ, vir, density, bath):
    t = perf_counter()
    short = ce_orbital._Chart(mf, occ, vir, density, bath, 2)
    _, two = _locked(short)
    del short
    full = ce_orbital._Chart(mf, occ, vir, density, bath, 3)
    middle = _blocked(full)
    xm, blocked = _locked(middle)
    # Embed the two columns with a null third column. No change of
    # spectators or normalization is allowed in this nesting check.
    emb = np.r_[
        xm[: middle.oz.size],
        np.column_stack((xm[middle.oz.size :], np.zeros(len(middle.cx)))).ravel(),
    ]
    err = abs(full.value(emb)[0] - middle.energy)
    x, three = _locked(full)
    loss = blocked["energy_eV"] - two["energy_eV"]
    gain = three["energy_eV"] - blocked["energy_eV"]
    if not (err < 1e-10 and loss >= -1e-7 and gain <= 1e-7):
        raise ArithmeticError("unresolved nesting of optimization spaces")
    out = dict(
        joint2=two,
        blocked2=blocked,
        joint3=three,
        embedding_error_Ha=err,
        spectator_blocking_eV=loss,
        third_promotion_eV=gain,
    )
    print("blocking and promotion", loss, gain, perf_counter() - t, flush=True)
    start = perf_counter()
    model = _Mobile(full, x)
    fixed, g = model.value(model.start)
    if abs(fixed - full.energy) > 1e-10:
        raise ArithmeticError("moving chart shifted the reference")
    out.update(fixed_particle_gradient_Ha=model.particle, angles=len(g) - len(x))
    print("particle residual", model.particle, flush=True)
    try:
        root = _stationary(model)
    except ArithmeticError as exc:
        out.update(
            status="unresolved",
            reason=str(exc),
            calls=model.steps,
            minimum_fidelity=model.lowest,
            wall_s=perf_counter() - t,
        )
        print("unresolved", str(exc), perf_counter() - start, flush=True)
        return out
    overlap, mu = model.observe(root)
    o, c, _, _ = model.unpack(root)
    frame = np.column_stack((o, model.p))
    metric = float(np.linalg.norm(frame.T @ model.s @ frame - np.eye(frame.shape[1])))
    ground = float(np.linalg.norm(model.o.T @ model.s @ model.p))
    if not (metric < 1e-9 and ground < 1e-9 and model.energy <= fixed + 1e-9):
        raise ArithmeticError("metric, branch or energy failure")
    out.update(
        status="restricted stationary singlet",
        energy_eV=model.energy * HARTREE_EV,
        release_eV=(model.energy - fixed) * HARTREE_EV,
        oscillator_strength=float(2 * model.energy / 3 * (mu @ mu)),
        transition_dipole_au=mu.tolist(),
        initial_final_overlap=overlap,
        minimum_fidelity=model.lowest,
        metric_residual=metric,
        ground_exclusion=ground,
        orbital_gradient_Ha=model.orbital,
        particle_gradient_Ha=model.particle,
        coefficient_gradient_Ha=model.coefficient,
        anchor_weight=float(c[0, 0] ** 2),
        singular_values=np.linalg.svd(c, compute_uv=False).tolist(),
        particle_principal_cosines=np.linalg.svd(
            model.p0.T @ model.s @ model.p, compute_uv=False
        ).tolist(),
        stability="full Hessian not checked",
        calls=model.steps,
        release_s=perf_counter() - start,
        wall_s=perf_counter() - t,
    )
    print("mobile", out["energy_eV"], model.steps, out["release_s"], flush=True)
    return out


def source():
    data = ce_variational.identity()
    me = Path(__file__).resolve()
    data["sha256"][str(me.relative_to(me.parents[2]))] = ce_structure.sha(me)
    return data


def run():
    inputs = source()
    if len(inputs["affinity"]) != 1 or set(inputs["threads"].values()) != {"1"}:
        raise RuntimeError("pin one CPU and one thread")
    t, cpu = perf_counter(), process_time()
    rows = []
    load = [os.getloadavg()[0]]
    for bvs in (False, True):
        start = perf_counter()
        mf, active, bath, info = ce_defect.solve("octahedral", constrained=bvs)
        print("ground", bvs, perf_counter() - start, flush=True)
        o, v, d, r = ce_response_block.response(mf, active, bath, nroots=96)
        print(
            "bright",
            r["first_bright_ct"]["energy_eV"],
            perf_counter() - start,
            flush=True,
        )
        result = evaluate(mf, o, v, d, bath)
        rows.append(
            dict(
                constrained=bvs,
                environment=info,
                bright=r["first_bright_ct"],
                roots=r["n_roots"],
                response_s=r["wall_s"],
                result=result,
                wall_s=perf_counter() - start,
            )
        )
        load.append(os.getloadavg()[0])
    if source() != inputs:
        raise RuntimeError("different source")
    return dict(
        source=inputs,
        results=rows,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=load,
        load_ok=max(load) < 16,
    )


if __name__ == "__main__":
    import sys

    ce_structure.dump(sys.argv[1], run())
