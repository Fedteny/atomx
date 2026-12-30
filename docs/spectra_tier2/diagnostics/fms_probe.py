"""Single-thread experiment with direct Oh projection, isolated in a fresh process."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit
from path_probe import inputs

from atomx.scattering import debye
from atomx.scattering import real_space as rs
from scripts import excited_cu_score as foil


@njit
def project(u, indices, columns, factors, size):
    # Each unfolded row has zero or one reduced coefficient. Iterate over
    # emitter sites and channels in original order. Signed complex basis.
    n = u.shape[1]
    out = np.zeros((size, size), np.complex128)
    for i in range(size):
        for site in range(indices.shape[1]):
            row = indices[i, site]
            if row < 0:
                continue
            for j in range(n):
                dest = columns[site, j]
                if dest >= 0:
                    out[i, dest] += u[row, j] * factors[site, j]
    return out


def fused(xyz, k_grid, lmax, reps, basis, *, leg_factor):
    n = (lmax + 1) ** 2
    if basis is None or np.any(np.diff(basis.indptr) > 1):
        raise ValueError("signed permutation orbits required")
    sites, ix = np.unique(reps // n, return_inverse=True)
    steps = xyz[sites, None, :] - xyz
    off = np.any(steps != 0, axis=-1)
    vectors, lookup = np.unique(steps[off], axis=0, return_inverse=True)
    block = np.full(off.shape, -1, dtype=int)
    block[off] = lookup.ravel()
    indices = block[ix] * n + (reps % n)[:, None]
    columns = np.full(len(xyz) * n, -1, dtype=np.int64)
    factors = np.zeros(len(columns), complex)
    loc = np.flatnonzero(np.diff(basis.indptr))
    columns[loc] = basis.indices
    factors[loc] = basis.data
    for u in rs._translation_blocks(vectors, k_grid, lmax, leg_factor=leg_factor):
        yield project(
            u.reshape(-1, n),
            indices,
            columns.reshape(-1, n),
            factors.reshape(-1, n),
            len(reps),
        )
        del u


def run(archive, work):
    xyz, p, d, kappa = inputs(archive)
    old = rs._propagators
    small = np.array([0, 30, 60])

    def legs(ids):
        def factor(k, r):
            return np.exp(
                -kappa[ids, None] * r
                - k * k * debye.correlated_debye_msrd(r, temperature_K=293)
            )

        return factor

    def call(kind, idx):
        try:
            rs._propagators = old if kind == "A" else fused
            return rs.k_edge_chi(xyz, p[idx], d[idx], cubic=True, leg_factor=legs(idx))
        finally:
            rs._propagators = old

    reps, basis = rs._cubic_z_basis(xyz, d, rs._lm(12))
    args = xyz, p[small], 12, reps, basis
    diffs = []
    for a, b in zip(
        old(*args, leg_factor=legs(small)),
        fused(*args, leg_factor=legs(small)),
        strict=True,
    ):
        diffs.append(np.linalg.norm(a - b) / np.linalg.norm(a))
    if not max(diffs) < 1.0e-12:
        raise ArithmeticError("matrix comparison")
    del a, b
    times = []
    loads = []
    with np.load(work / "cu8.npz") as z:
        if z["real_space"] != foil.sha256(Path(rs.__file__)) or z[
            "source"
        ] != foil.sha256(archive):
            raise ValueError("wrong archive")
        prior = z["full"]
        single = z["exact"][0]
    for kind in "ABBAABBA":
        loads.append(os.getloadavg()[0])
        start = time.perf_counter()
        res = call(kind, small)
        times.append((kind, time.perf_counter() - start))
        np.testing.assert_allclose(res.full, prior[small], atol=1e-9, rtol=0)
        print(times[-1], flush=True)
    loads.append(os.getloadavg()[0])
    whole = call("B", slice(None))
    err = float(max(abs(whole.full - prior)))
    one = float(max(abs(whole.single - single)))
    if err >= 1e-9 or one >= 1e-9 or max(whole.residual) > 1e-9:
        raise ArithmeticError("spectrum comparison")
    return dict(
        code=foil.sha256(Path(__file__)),
        real_space=foil.sha256(Path(rs.__file__)),
        source=foil.sha256(archive),
        channel_count=whole.channels,
        diffs=diffs,
        times=times,
        load=loads,
        guard=max(loads) <= 8,
        maximum_full=err,
        maximum_single=one,
        residual=float(max(whole.residual)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "work", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(run(a.archive, a.work), indent=2, allow_nan=False) + "\n"
    )
