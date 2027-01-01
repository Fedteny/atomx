"""Mass-weighted multi-frequency solve for the CeO16 optical vertex.

Following ce_light, set q=p/2 and y=(z,q). Eliminating only the
time-odd electronic variable gives the affine symmetric pencil

  (K - w^2 T) y = -(mu, u/2),
  K = [[H+, -2 F.T],[-2 F, A]],  T = diag(inv(H-), M).

One Cholesky factor L of K-w_max^2 T certifies stability throughout
the interval because T is positive definite. Solve all lower shifts
in a common Krylov space for L^-1 T L^-T. The prescribed frequencies
are never interpolated. Validate the Cartesian, unsymmetrized forward
and backward residuals of *every* solution with independent DF actions.
"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from docs.branch_physics import ce_light, ce_modes


def _project(apply, rhs, shift):
    """Reorthogonalized Galerkin solve with a direct transformed residual."""
    scale = np.linalg.norm(rhs)
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("empty drive")
    n = len(rhs)
    q = np.empty((n, min(n, 96)), order="F")
    bq = np.empty_like(q, order="F")
    q[:, 0] = rhs / scale
    for k in range(q.shape[1]):
        v = q[:, : k + 1]
        t = bq[:, : k + 1]
        t[:, k] = apply(v[:, k])
        h = v.T @ t
        if not np.allclose(h, h.T, rtol=0, atol=1e-9):
            raise ArithmeticError("lost symmetry of mass action")
        source = v.T @ rhs
        c = np.column_stack(
            [np.linalg.solve(np.eye(k + 1) + s * h, source) for s in shift]
        )
        sol = v @ c
        residual = np.linalg.norm(sol + (t @ c) * shift - rhs[:, None], axis=0) / scale
        if np.max(residual) < 1e-13:
            return sol, dict(dimension=k + 1, relative=residual.tolist())
        if k + 1 == q.shape[1]:
            break
        u = t[:, k] - v @ h[:, k]
        u -= v @ (v.T @ u)
        r = np.linalg.norm(u)
        if not r > 0:
            break
        q[:, k + 1] = u / r
    raise ArithmeticError("unconverged shifted Galerkin solves")


def solve(plus, im, fo, drive, u, bath, w, inv_mass):
    """Use both exterior and electronic sources with the same sign."""
    n = len(plus)
    r = len(bath)
    if not (
        w.ndim == 1
        and len(w) > 0
        and np.isrealobj(w)
        and np.isfinite(w).all()
        and inv_mass > 0
        and np.isfinite(inv_mass)
        and im.shape == (n, n)
        and fo.shape == (r, n)
        and drive.shape == (n,)
        and u.shape == (r,)
    ):
        raise ValueError("invalid optical inputs")
    edge = np.max(w * w)
    a = np.empty((n + r, n + r), order="F")
    a[:n, :n] = plus - edge * im
    a[:n, n:] = -2 * fo.T
    a[n:, :n] = -2 * fo
    a[n:, n:] = bath
    a[n:, n:].flat[:: r + 1] -= edge / inv_mass
    l = ce_light._chol(a)
    del a

    def transformed(v):
        z = solve_triangular(l, v, lower=True, trans="T", check_finite=False)
        z[:n] = im @ z[:n]
        z[n:] /= inv_mass
        return solve_triangular(l, z, lower=True, check_finite=False)

    source = -np.r_[drive, u / 2]
    y, report = _project(
        transformed, solve_triangular(l, source, lower=True), edge - w * w
    )
    roots = solve_triangular(l, y, lower=True, trans="T", check_finite=False)
    z = roots[:n]
    p = 2 * roots[n:]
    m = (im @ z) * w
    external = []
    for freq in w:
        b = bath.copy()
        b.flat[:: r + 1] -= freq**2 / inv_mass
        external.append(-cho_solve((ce_light._chol(b), True), u))
    return z.T, m.T, p.T, np.asarray(external), report


def driven(data, w, workers=8):
    t = perf_counter()
    lines = [ce_light.Sector(data["labels"], data["gaps"], k) for k in range(4)]
    ids = ce_light.axes(lines, data["dipole"])
    n = max(len(line.gap) for line in lines)
    # Eight simultaneous dense work arrays per active axis plus four
    # Gram blocks. Reserve 6 GiB for contraction scratch and the process.
    estimate = (
        sum(x.nbytes for x in data.values())
        + 8 * (28 * (n + len(data["fo"])) ** 2)
        + 6 * 2**30
    )
    if workers != 8 or estimate > 47 * 2**30:
        raise MemoryError(f"CeO16 peak estimate {estimate}")
    print("size", n, estimate / 2**30, flush=True)

    def gram(line):
        t = line.columns(data["ov"])
        return t.T @ t

    def collect(axis):
        line = lines[ids[axis]]
        plus, minus = ce_light.blocks(line, lines, direct, data["oo"], data["vv"])
        print("blocks", axis, perf_counter() - t, flush=True)
        im = ce_light.inverse(minus)
        del minus
        fo = line.columns(data["fo"])
        d = line.columns(data["dipole"])[axis]
        u = np.tile(ce_modes._AXES[axis], len(fo) // 3)
        z, m, p, q, report = solve(
            plus,
            im,
            fo,
            d,
            u,
            data["hessian"],
            w,
            ce_light.inverse_mass(float(data["cell"])),
        )
        print("solved", axis, report["dimension"], perf_counter() - t, flush=True)
        full = np.zeros((2, len(w), *data["gaps"].shape))
        full.reshape(2, len(w), -1)[:, :, line.indices] = z, m
        return full, p, q, report

    def validate(task):
        axis, i = task
        full, p, q, _ = roots[axis]
        return ce_light.check(data, axis, w[i], *full[:, i], p[i], q[i])

    with ThreadPoolExecutor(workers) as pool:
        direct = list(pool.map(gram, lines))
        first = perf_counter()
        print("Gram", first - t, flush=True)
        roots = list(pool.map(collect, range(3)))
        direct.clear()
        second = perf_counter()
        tasks = [(axis, i) for i in range(len(w)) for axis in range(3)]
        tensors, checks = zip(*pool.map(validate, tasks), strict=True)
    terms = np.array(tensors).reshape(len(w), 3, 5, 12, 12).transpose(0, 2, 1, 3, 4)
    report = dict(
        sizes=[len(line.gap) for line in lines],
        irreps=ids,
        omega_Ha=w.tolist(),
        gram_s=first - t,
        solve_s=second - first,
        check_s=perf_counter() - second,
        estimate_bytes=estimate,
        krylov=[r[3] for r in roots],
        axes=[list(checks[k::3]) for k in range(3)],
    )
    return terms, report
