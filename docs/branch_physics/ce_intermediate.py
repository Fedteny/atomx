"""Full fermion-constrained intermediate Hamiltonian in the polar(X) model.

In the 2h1p and 2p1h spaces apply J^T D J separately, where J embeds a
minimal real vector isometrically into both spin channels, in mode
coordinates. J J^T is the antisymmetrizer. No projected orbital or
screening mode is discarded. Solve the resulting full augmented Hermitian
eigenproblem, using branch-separated trials to avoid pollution of the pole
gap. The Ritz residuals are checked against the original signed mode
Hamiltonian in the constrained space. Energies are Hartree.

This enforces intermediate exchange within the inherited clamped SVP
mode model. It does not supply a conserving optical vertex or independent
particle-particle and hole-hole ladders.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from docs.branch_physics import (
    ce_grid128,
    ce_host,
    ce_multid,
    ce_permutation,
    ce_precision,
    ce_structure,
    ce_survey,
    ce_vertex,
)
from docs.branch_physics import (
    ce_intermediate_frame as frames,
)
from scripts.experimental_sources import ce_efg, ce_film, ce_mg

# Orthogonal spin columns (sqrt(3),1)/2 and (1,-sqrt(3))/2 multiply
# (Z-Z^T)/2 and (Z+Z^T)/2 respectively. The transpose swaps like fermions.
A = (np.sqrt(3.0) + 1) / 4
B = (np.sqrt(3.0) - 1) / 4


def embed(z, axis):
    other = z.swapaxes(1, axis)
    return np.stack((A * z - B * other, -B * z - A * other))


def restrict(w, axis):
    s, t = w
    return A * (s - t.swapaxes(1, axis)) - B * (t + s.swapaxes(1, axis))


def rotation(w, matrices, inverse):
    """Rotate to (inverse=False) or from electronic-mode coordinates."""
    return ce_permutation._map(w, matrices, inverse=inverse)


class Branch:
    """One spectator order. The pole consists of spectator plus signed mode.

    In the bare pair coordinates the same dense matrix can be reused for
    every spectator in a given sector. The preconditioner is used only to
    propose trial vectors, never to approximate the equations or residual.
    """

    def __init__(self, no, nv, matrices, poles, v, holes, pool):
        if (
            not isinstance(holes, bool)
            or min(no, nv) < 1
            or poles.shape != (2 * (no + nv) * no * nv,)
            or poles.dtype != np.float64
            or v.ndim != 2
            or v.shape[1] != poles.size
            or v.dtype != np.float64
            or not np.isfinite(v).all()
            or not np.isfinite(poles).all()
        ):
            raise ValueError("complete real time orders required")
        self.axis = 2 if holes else 3
        sl = slice(None, no) if holes else slice(no, None)
        self.ns = no if holes else nv
        self.shape = (self.ns, no, nv)
        self.dim = self.ns * no * nv
        self.pool = pool
        self.matrices = matrices
        self.poles = poles.reshape(2, no + nv, no * nv)[:, sl]
        self.offset = self.poles[0, :, 0] - self.poles[0, 0, 0]
        self.blocks = []
        diag = np.empty((2, no * nv))
        covered = np.zeros_like(diag, dtype=int)
        if (
            not np.max(abs(self.poles - self.offset[None, :, None] - self.poles[:, :1]))
            < 1e-11
        ):
            raise ValueError("nonadditive spectator spectrum")
        for spin, idx, u in matrices:
            if (
                spin not in (0, 1)
                or idx.ndim != 1
                or len(idx) == 0
                or idx.dtype.kind not in "iu"
                or u.dtype != np.float64
                or len(idx) != len(u)
                or u.shape != (len(idx), len(idx))
                or not (0 <= min(idx) <= max(idx) < no * nv)
            ):
                raise ValueError("invalid mode sector")
            if not np.max(abs(u.T @ u - np.eye(len(u)))) < 1e-10:
                raise ArithmeticError("nonisometric sector")
            np.add.at(covered[spin], idx, 1)
            d = (u * self.poles[spin, 0, idx]) @ u.T
            diag[spin, idx] = d.diagonal()
            self.blocks.append((spin, idx, d))
        if not np.all(covered == 1):
            raise ValueError("missing or duplicate modes")
        base = (self.offset[:, None] + diag.mean(axis=0)).reshape((1, *self.shape))
        self.pre = ((base + base.swapaxes(1, self.axis)) * 0.5).reshape(-1)
        self.source = v.reshape(len(v), 2, no + nv, no * nv).transpose(1, 0, 2, 3)[
            :, :, sl, :
        ]
        raw = rotation(self.source, matrices, True).reshape(2, len(v), *self.shape)
        self.leg = restrict(raw, self.axis).reshape(len(v), -1)
        self.leak = float(
            np.linalg.norm(
                embed(self.leg.reshape(len(v), *self.shape), self.axis) - raw
            )
        )
        if not self.leak < 1e-9:
            raise ArithmeticError("input is not antisymmetric")

    def apply(self, z):
        """J^T D J. Keep all time-order and spin phases."""
        legs = embed(z.reshape(len(z), *self.shape), self.axis).reshape(
            2, len(z) * self.ns, -1
        )
        result = np.empty_like(legs)

        def work(block):
            spin, idx, d = block
            x = legs[spin][:, idx]
            result[spin][:, idx] = x @ d

        list(self.pool.map(work, self.blocks))
        result = result.reshape(2, len(z), self.ns, -1)
        result += self.offset[None, None, :, None] * legs.reshape(result.shape)
        return restrict(result.reshape(2, len(z), *self.shape), self.axis).reshape(
            z.shape
        )

    def modes(self, z):
        w = embed(z.reshape(len(z), *self.shape), self.axis)
        return rotation(w.reshape(2, len(z), self.ns, -1), self.matrices, False)

    def back(self, w):
        bare = rotation(w, self.matrices, True)
        return restrict(bare.reshape(2, w.shape[1], *self.shape), self.axis).reshape(
            w.shape[1], -1
        )

    def check(self, energy, c, z):
        """Original pole representation, without the spectator decomposition."""
        mode = self.modes(z)
        lhs = mode * (self.poles[:, None] - energy[None, :, None, None])
        rhs = c.T @ self.source.transpose(1, 0, 2, 3).reshape(len(self.leg), -1)
        residual = lhs + rhs.reshape(len(energy), 2, self.ns, -1).transpose(1, 0, 2, 3)
        center = (
            mode.transpose(1, 0, 2, 3).reshape(len(energy), -1)
            @ self.source.transpose(1, 0, 2, 3).reshape(len(self.leg), -1).T
        )
        defect = self.back(residual)
        gram = mode.transpose(1, 0, 2, 3).reshape(len(energy), -1)
        gram = gram @ gram.T
        if not np.max(abs(gram - z @ z.T)) < 1e-10:
            raise ArithmeticError("nonisometric tail")
        return center.T, np.einsum("ij,ij->i", defect, defect), gram

    def end_sigma(self, x):
        """Unrestricted endpoint projection for the eigenvalue-count bound."""
        v = self.source.transpose(1, 0, 2, 3).reshape(len(self.leg), -1)
        q = 1 / (x - self.poles.ravel())
        out = np.zeros((len(v), len(v)))
        for start in range(0, len(q), 65536):
            k = slice(start, start + 65536)
            out += (v[:, k] * q[k]) @ v[:, k].T
        return out


class Trial:
    """Orthonormal Davidson expansion within a single time order."""

    def __init__(self, branch, maxdim):
        self.b = branch
        self.capacity = min(maxdim, branch.dim)
        self.storage = np.empty((2, self.capacity, branch.dim))
        self.h = np.empty((self.capacity, self.capacity))
        self.m = np.empty((self.capacity, len(branch.leg)))
        self.size = 0

    def arrays(self):
        n = self.size
        return self.storage[0, :n], self.storage[1, :n], self.h[:n, :n], self.m[:n]

    def extend(self, x):
        a, d, _, _ = self.arrays()
        old = self.size
        norms = np.linalg.norm(x, axis=1)
        if not (len(x) > 0 and np.all(norms > 0)) or old + len(x) > self.capacity:
            raise ArithmeticError("invalid Davidson expansion")
        x = x / norms[:, None]
        for _ in range(2):
            if old:
                x -= (x @ a.T) @ a
            l = cholesky(x @ x.T, lower=True)
            x = solve_triangular(l, x, lower=True)
        if not (
            np.max(abs(x @ x.T - np.eye(len(x)))) < 1e-10
            and (not old or np.max(abs(x @ a.T)) < 1e-10)
        ):
            raise ArithmeticError("lost Davidson orthogonality")
        self.size += len(x)
        sl = slice(old, self.size)
        y = self.b.apply(x)
        self.storage[0, sl] = x
        self.storage[1, sl] = y
        self.h[sl, :old] = x @ d.T
        self.h[:old, sl] = self.h[sl, :old].T
        self.h[sl, sl] = x @ y.T
        self.m[sl] = x @ self.b.leg.T

    def tail(self, e, c, u):
        a, d, _, _ = self.arrays()
        z = u.T @ a
        r = c.T @ self.b.leg + u.T @ d - e[:, None] * z
        return z, r


def arrow(f, trials):
    start = len(f)
    n = start + sum(x.size for x in trials)
    h = np.zeros((n, n))
    h[:start, :start] = f
    slices = []
    for trial in trials:
        _, _, d, m = trial.arrays()
        sl = slice(start, start + trial.size)
        slices.append(sl)
        h[sl, : len(f)] = m
        h[: len(f), sl] = m.T
        h[sl, sl] = d
        start += trial.size
    if not np.max(abs(h - h.T)) < 1e-10:
        raise ArithmeticError("non-Hermitian trial")
    return h, slices


def certify(f, trials, e, c, tails, lower, upper):
    """Certify the root count as well as proximity to an exact eigenvalue.

    A Hermitian residual guarantees an eigenvalue in each disjoint interval.
    For a boundary x inside the gap, the positive hole contribution is
    bounded below by Galerkin and the negative particle term by *relaxing*
    its intermediate constraint. The resulting lower surrogate bounds
    the number of crossings below x from above by monotonicity.
    """
    gram = c.T @ c
    r = f @ c - c * e
    norm2 = 0
    for trial, z in zip(trials, tails, strict=True):
        y, w, g = trial.b.check(e, c, z)
        r += y
        norm2 += w
        gram += g
    err = float(np.max(abs(gram - np.eye(len(e)))))
    rho = np.sqrt((norm2 + np.sum(r * r, axis=0)) / gram.diagonal())
    print("full residual", rho.max(), err, flush=True)
    if not (
        max(rho) < 1e-12
        and err < 1e-9
        and np.all(np.diff(e) > 2 * max(rho))
        and lower < e[0] - rho[0]
        and e[-1] + rho[-1] < upper
    ):
        raise ArithmeticError("unresolved projected roots")
    x = e[-1] + 1e-8
    if not x < upper:
        raise ArithmeticError("unresolved pole margin")
    _, _, dh, mh = trials[0].arrays()
    h = (
        f
        + mh.T @ np.linalg.solve(x * np.eye(len(dh)) - dh, mh)
        + trials[1].b.end_sigma(x)
    )
    margin = float(np.linalg.eigvalsh(h)[len(e)] - x)
    print("count margin", margin, flush=True)
    if not margin > 1e-8:
        raise ArithmeticError("low branch count not certified")
    return dict(
        residual_Ha=rho.tolist(),
        augmented_metric_error=err,
        min_margin_Ha=float(min(e[0] - lower, upper - e[-1])),
        boundary_Ha=float(x),
        lower_surrogate_margin_Ha=margin,
    )


def fixed_direction(f, trials, control):
    """A posteriori check of the earlier Schur bounds, at unchanged E and c.

    For a positive A the quadratic-form error of a Galerkin inverse is
    r.T A^-1 r, bounded by ||r||^2 / min_eig(A). The particle and hole
    terms have opposite signs, so construct directional intervals.
    """
    old, c = control
    e = np.asarray(old["energies_Ha"])
    delta = np.einsum("ij,ij->j", c, f @ c) - e
    lo = delta.copy()
    hi = delta.copy()
    for i, trial in enumerate(trials):
        _, _, h, v = trial.arrays()
        src = v @ c
        u = np.stack(
            [
                np.linalg.solve(a * np.eye(len(h)) - h, b)
                for a, b in zip(e, src.T, strict=True)
            ],
            axis=1,
        )
        _, r = trial.tail(e, c, u)
        term = np.einsum("ij,ij->j", u, src)
        margin = e - trial.b.poles.max() if i == 0 else trial.b.poles.min() - e
        err = np.einsum("ij,ij->i", r, r) / margin
        lo += term - (err if i else 0.0)
        hi += term + (0.0 if i else err)
    bound = old["internal_bound"]
    if not (
        np.all(hi >= np.array(bound["lower_Ha"]) - 1e-11)
        and np.all(lo <= np.array(bound["upper_Ha"]) + 1e-11)
        and np.all(hi >= lo)
    ):
        raise ArithmeticError("incompatible projected resolvent bounds")
    return dict(lower_Ha=lo.tolist(), upper_Ha=hi.tolist())


def solve(f, branches, n=12, maxiter=32, control=None):
    """Compute the lowest n roots in the common open pole gap."""
    if (
        len(branches) != 2
        or not 0 < n < len(f)
        or f.shape != (len(f), len(f))
        or not np.isrealobj(f)
        or not np.max(abs(f - f.T)) < 1e-11
    ):
        raise ValueError("invalid center")
    if [b.axis for b in branches] != [2, 3] or any(
        len(b.leg) != len(f) for b in branches
    ):
        raise ValueError("expected both matching time orders")
    lower, upper = branches[0].poles.max(), branches[1].poles.min()
    if not lower < upper:
        raise ArithmeticError("empty pole gap")
    budget = 16 * sum(min(maxiter * n, b.dim) * b.dim for b in branches)
    if budget > 7 * 1024**3:
        raise MemoryError("Davidson trial workspace exceeds 7 GiB")
    trials = [Trial(b, maxiter * n) for b in branches]
    history = []
    start = perf_counter()
    for step in range(maxiter + 1):
        h, slices = arrow(f, trials)
        roots, vectors = eigh(h, driver="evd")
        ix = np.flatnonzero((roots > lower) & (roots < upper))
        if len(ix) < n:
            raise ArithmeticError("not enough provisional central roots")
        e = roots[ix[:n]]
        vectors = vectors[:, ix[:n]]
        c = vectors[: len(f)]
        tails = []
        rs = []
        for trial, sl in zip(trials, slices, strict=True):
            z, r = trial.tail(e, c, vectors[sl])
            tails.append(z)
            rs.append(r)
        norms = np.array([np.linalg.norm(r, axis=1) for r in rs])
        residual = np.linalg.norm(norms, axis=0)
        history.append(
            dict(
                max_residual_Ha=float(residual.max()),
                dimensions=[t.size for t in trials],
                cumulative_s=perf_counter() - start,
            )
        )
        print(step, history[-1], flush=True)
        if max(residual) < 3e-13:
            break
        if step == maxiter:
            raise ArithmeticError("Davidson did not converge")
        for k, (trial, r) in enumerate(zip(trials, rs, strict=True)):
            keep = norms[k] > 1e-13
            if np.any(keep):
                trial.extend(r[keep] / (e[keep, None] - trial.b.pre[None]))
    cert = certify(f, trials, e, c, tails, lower, upper)
    if control is not None:
        cert["fixed_direction"] = fixed_direction(f, trials, control)
    weight = np.sum(c * c, axis=0)
    if not (np.min(weight) > 0 and np.max(weight) <= 1 + 1e-12):
        raise ArithmeticError("nonphysical residue")
    eff, active, info = ce_multid._align(e, c / np.sqrt(weight))
    return (
        eff,
        active,
        dict(
            info,
            **cert,
            energies_Ha=e.tolist(),
            residue=weight.tolist(),
            iterations=history,
            trial_budget_bytes=budget,
            gap_Ha=[float(lower), float(upper)],
            source_leak_Ha=[b.leak for b in branches],
            center_gram=(c.T @ c).tolist(),
            hole_tail_norm2=np.einsum("ij,ij->i", tails[0], tails[0]).tolist(),
            particle_tail_norm2=np.einsum("ij,ij->i", tails[1], tails[1]).tolist(),
        ),
    )


def endpoint(folder, name, record, old, pool, branch):
    t = perf_counter()
    path = folder / f"bare_{name}.npz"
    if ce_structure.sha(path) != record["sha"]:
        raise ValueError("stale frame")
    response = record["response"]
    no, nv = response["no"], response["nv"]
    if (name, no, nv) not in (("ghost", 13, 160), ("cluster", 53, 120)):
        raise ValueError("different SVP reference")
    with np.load(path) as src:
        f, v, poles, centers, mu = (
            src[k] for k in ("f", f"{branch}_v", "poles", f"{branch}_centers", "mu")
        )
        mats = [
            (int(src[f"spin{i}"]), src[f"idx{i}"], src[f"u{i}"])
            for i in range(record["n_matrices"])
        ]
    if not (
        f.shape == (36, 36)
        and v.shape == (36, 2 * (no + nv) * no * nv)
        and poles.shape == v.shape[1:]
    ):
        raise ValueError("incomplete antisymmetrized model")
    control = old["spaces"][branch]
    hc, uc, _ = ce_multid._align(np.array(control["energies_Ha"]), centers)
    branches = [Branch(no, nv, mats, poles, v, side, pool) for side in (True, False)]
    prep = perf_counter() - t
    h, u, report = solve(f, branches, control=(control, centers))

    def optical(a, b):
        return a, b.T @ mu @ b

    results = dict(control=optical(hc, uc), constrained=optical(h, u))
    overlap = np.linalg.svd(uc.T @ u, compute_uv=False)
    if not (overlap[-1] ** 2 > 0.5 and overlap[0] < 1 + 1e-10):
        raise ArithmeticError("changed low orbital assignment")
    report.update(
        principal_cos2=(overlap**2).tolist(),
        control_energies_Ha=control["energies_Ha"],
        control_residue=control["residue"],
        delta_Ha=np.subtract(report["energies_Ha"], control["energies_Ha"]).tolist(),
        matrices_Ha={k: value[0].tolist() for k, value in results.items()},
        dipoles_au={k: value[1].tolist() for k, value in results.items()},
        branch_dimensions=[b.dim for b in branches],
        through_preparation_s=prep,
        wall_s=perf_counter() - t,
    )
    return results, report


def build_bands(results, diag):
    bands = {}
    for name in ("control", "constrained"):
        h, mu = results["cluster"][name]
        field = h - results["ghost"][name][0]
        b = ce_grid128._bands(
            diag[[0, 6, 14, 18]], ce_survey._lift(field), ce_survey._lift(mu)
        )
        b.update(increment_cm1=ce_host._summary(field))
        bands[name] = b
    return bands


def identity(branch):
    src = frames.identity()
    for file in (__file__, ce_grid128.__file__, ce_survey.__file__):
        p = Path(file).resolve()
        src["sha256"][str(p.relative_to(frames.ROOT))] = ce_structure.sha(p)
    src.update(exchange="Pi (E-Pi D Pi)^-1 Pi on constrained range", source_leg=branch)
    return src


def run(folder, db, branch):
    if branch not in ("charge", "projected"):
        raise ValueError("expected charge or projected source")
    source = identity(branch)
    if len(source["affinity"]) != 3 or set(source["threads"].values()) != {"1"}:
        raise RuntimeError("expected three cores and one thread per kernel")
    frame_file = folder / "bare.json"
    sha = ce_structure.sha(frame_file)
    record = json.loads(frame_file.read_bytes())
    if record["source"] != json.loads(json.dumps(frames.identity())):
        raise ValueError("different ground or response identity")
    prev = json.loads(frames.BASE.read_bytes())
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    fields = {}
    reports = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key in ("ghost", "cluster"):
            print(key, flush=True)
            fields[key], reports[key] = endpoint(
                folder, key, record["endpoints"][key], prev[key], pool, branch
            )
            load.append(os.getloadavg()[0])
    bands = build_bands(fields, np.array(record["diag_Ha"]))
    err = ce_survey._delta(bands["control"], prev["bands"][branch])
    obs = ce_vertex.score(record["gas"], db)
    studies = dict(
        paterek=ce_efg.read(db), zapadlik=ce_mg.read(db), film=ce_film.read(db)
    )
    for key, b in bands.items():
        b.update(ce_precision.score(b["bands_cm1"], obs, studies))
        print(key, b["bands_cm1"][:2], flush=True)
    elapsed = perf_counter() - t
    if identity(branch) != source or sha != ce_structure.sha(frame_file):
        raise RuntimeError("changed source or ground record")
    total_cpu = record["cpu_with_children_s"] + sum(os.times()[:4]) - sum(cpu[:4])
    return dict(
        source=source,
        frame_sha=sha,
        frame=record,
        roots=reports,
        bands=bands,
        control_replay=err,
        load=load,
        load_ok=max(load + record["load"]) < 16,
        solve_and_score_s=elapsed,
        total_stage_s=record["wall_s"] + elapsed,
        cpu_with_children_s=total_cpu,
        solver_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[4], run(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
