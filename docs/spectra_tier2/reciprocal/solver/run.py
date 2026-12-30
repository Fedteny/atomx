"""Compare LAPACK kernels on the same reciprocal, complex-symmetric Cu system."""

import os
import time
from time import perf_counter as now

import numpy as np
import snap as rs
from scipy.linalg.lapack import zgesv, zsysv, zsysv_lwork

from atomx.scattering import debye
from scripts.tier2_cu_predict import COMPACT, inputs


def compare(i, u, b, pa, order, values, lw):
    A = np.eye(len(b)) - b[:, None] * u * b
    rhs = b[:, None] * u[:, pa]
    out = u[pa] * b
    x = np.linalg.solve(A, rhs)
    assert np.array_equal(b, b[order])
    S = values[:, None] * A[order]
    s = values[:, None] * rhs[order]
    err = np.linalg.norm(S - S.T) / np.linalg.norm(S)
    print(
        "index",
        i,
        "resid_orig",
        np.linalg.norm(A @ x - rhs),
        "relrecip",
        err,
        "maxrecip",
        abs(S - S.T).max(),
    )
    assert err < 1e-10

    def run(kind):
        T = S.copy(order="F")
        c = s.copy(order="F")
        t = now()
        cpu = time.process_time()
        if kind == "A":
            _, _, y, info = zgesv(T, c, overwrite_a=1, overwrite_b=1)
        else:
            _, _, y, info = zsysv(T, c, lower=0, lwork=lw, overwrite_a=1, overwrite_b=1)
        dt = now() - t
        ratio = (time.process_time() - cpu) / dt
        residual = np.linalg.norm(A @ y - rhs) / max(np.linalg.norm(rhs), 1.0)
        f_err = abs(out @ (x - y)).max()
        load = os.getloadavg()[0]
        print(
            kind,
            "t",
            round(dt, 6),
            "cpu",
            round(ratio, 5),
            "load",
            round(load, 2),
            "origres",
            residual,
            "complex",
            f_err,
            "dy",
            np.linalg.norm(x - y),
        )
        assert info == 0 and residual < 1e-9 and f_err < 1e-10
        return dt, load < 16 and ratio >= 0.85

    run("A")
    run("B")
    if i == 30:
        pairs = [{k: run(k) for k in pair} for pair in ("AB", "BA", "AB", "BA")]
        valid = all(ok for pair in pairs for _, ok in pair.values())
        median = np.median([q["A"][0] / q["B"][0] for q in pairs])
        print("median", median if valid else "load guard failed")


def main():
    if not __debug__ or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Run with assertions enabled and pin to one CPU")
    (xyz, p, delta, kappa), _ = inputs(COMPACT)
    lm = rs._lm(12)
    m = np.array(lm)[:, 1]
    n = len(m)
    r, Q = rs._cubic_z_basis(xyz, delta, lm)
    M = len(r)
    ix = np.arange(n * len(xyz))
    mm = m[ix % n]
    # Bilinear reciprocal metric. Q.T is deliberately not conjugated.
    G = Q.T @ Q[ix - 2 * mm].multiply(np.where(mm % 2, -1.0, 1.0)[:, None])
    G = G.tocsr()
    G.eliminate_zeros()
    assert M == 1929 and np.all(np.diff(G.indptr) == 1)
    order = G.indices
    values = G.data / 16
    assert np.all(order[order] == np.arange(M)) and np.array_equal(
        values, values[order]
    )
    print("G", M, np.count_nonzero(order != np.arange(M)), np.unique(values))
    pa = np.flatnonzero(r == 2)
    assert pa.size == 1 and order[pa] == pa
    ell = np.array(lm)[r % n, 0]
    ids = [0, 30, 60]

    def factor(k, d):
        return np.exp(
            -kappa[ids, None] * d
            - k * k * debye.correlated_debye_msrd(d, temperature_K=293)
        )

    size, info = zsysv_lwork(M, lower=0)
    assert info == 0
    lw = int(size.real)
    print("lwork", lw)
    matrices = rs._propagators(xyz, p[ids], 12, r, Q, leg_factor=factor)
    for i, u in zip(ids, matrices, strict=True):
        b = np.sqrt(0.5 * np.expm1(2j * delta[i, r // n, ell]))
        compare(i, u, b, pa, order, values, lw)


if __name__ == "__main__":
    main()
