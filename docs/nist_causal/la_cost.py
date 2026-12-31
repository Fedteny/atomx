"""Matched LCO static-kernel costs, with the full explicit charge tensor as oracle."""

import argparse
import json
import os
import resource
from pathlib import Path
from time import monotonic, process_time

import numpy as np
from pyscf import lib
from scipy.linalg import solve

from docs.nist_causal import la_transfer

model = la_transfer.model
digest = model.digest
optimized = la_transfer.reaction.transfer_reaction


def explicit(h, f, b, gap):
    """Assemble both charge operators after the same auxiliary-space solve."""
    na, nh, nv = len(b), h.shape[1], f.shape[1]
    weights = b.reshape(na, -1) / np.sqrt(gap.ravel())
    gram = weights @ weights.T
    pairs = np.column_stack((h.reshape(na, -1), f.reshape(na, -1)))
    lhs = np.eye(na) + 4 * gram
    rhs = gram @ pairs
    field = solve(lhs, rhs, assume_a="pos")
    err = np.linalg.norm(lhs @ field - rhs) / max(np.linalg.norm(rhs), 1e-15)

    def expand(a, c):
        return (
            np.einsum("ij,pab->piajb", np.eye(nh), c)
            - np.einsum("pji,ab->piajb", a, np.eye(nv))
        ).reshape(na, nh * nv, nh * nv)

    u = field[:, : nh**2].reshape(h.shape)
    v = field[:, nh**2 :].reshape(f.shape)
    m = np.einsum("pij,pjk->ik", expand(h, f), expand(u, v), optimize=True)
    e = np.einsum("pij,pjk->ik", f, v, optimize=True)
    return -(m + m.T), -(e + e.T), err


def run(folder):
    if lib.num_threads() != 1:
        raise ValueError("benchmark requires a single numerical thread")
    start = monotonic()
    sources = la_transfer.sources()
    path = folder / "lco_static.npz"
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        if info["sources"] != sources or info["tag"] != "lco":
            raise ValueError("changed fragment")
        ref = z["full"], z["particle"]
    basis, _ = model.contract(3)
    atom, _ = model.solve(basis, "")
    frame = model.prev.target(atom, 3)
    mf, ground = model.solve(basis, "lco")
    if ground["input_sha256"] != info["ground"]["input_sha256"]:
        raise ValueError("SCF input")
    c, occ, virt, gap, *_ = model.prev.partition(mf, frame)
    nh, nv = len(occ), len(virt)
    top = nh + nv
    data = np.empty((mf.with_df.get_naoaux(), top, c.shape[1]))
    first = 0
    for block in mf.with_df.loop(blksize=24):
        data[first : first + len(block)] = c[:, :top].T @ lib.unpack_tril(block) @ c
        first += len(block)
    if (first, nh, nv) != (920, 48, 21):
        raise ValueError("wrong dimensions")
    h, f, b = data[:, :nh, :nh], data[:, nh:top, nh:top], data[:, 3:nh, top:]

    def measure(func, n):
        t, p = monotonic(), process_time()
        a, e, res = func(h[:, :n, :n], f, b, gap)
        item = dict(
            kernel=func.__name__,
            wall_s=monotonic() - t,
            cpu_s=process_time() - p,
            residual=res,
        )
        if res > 1e-9:
            raise ArithmeticError("unconverged direct RPA")
        return a * model.EV, e * model.EV, item

    full, particle, full_time = measure(optimized, nh)
    for v, w in zip((full, particle), ref, strict=True):
        np.testing.assert_allclose(v, w, rtol=0, atol=1e-10)
    rows = {}
    # Only the h-sector test size changes. All 12,960 polarization pairs stay.
    for n in (3, 6):
        r, s, _ = measure(explicit, n)
        a, e, _ = measure(optimized, n)
        values = []
        err = 0.0
        for i in range(4):
            for fun in (explicit, optimized) if i % 2 == 0 else (optimized, explicit):
                m, d, row = measure(fun, n)
                err = max(err, np.max(abs(m - r)), np.max(abs(d - s)))
                values.append(row)
        if max(err, np.max(abs(r - a)), np.max(abs(s - e))) > 1e-9:
            raise ArithmeticError("direct tensor mismatch")
        rows[n] = dict(pairs=gap.size, max_diff_eV=err, times=values)
        print(n, err, [round(z["wall_s"], 3) for z in values], flush=True)
    if la_transfer.sources() != sources:
        raise ValueError("source changed")
    record = dict(
        sources=sources,
        script=digest(Path(__file__).read_bytes()),
        fragment_sha256=digest(path.read_bytes()),
        input_arrays_sha256=[digest(x.tobytes()) for x in (h, f, b, gap)],
        load=os.getloadavg(),
        rows=rows,
        full=full_time,
        wall_s=monotonic() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (folder / "cost.json").write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
