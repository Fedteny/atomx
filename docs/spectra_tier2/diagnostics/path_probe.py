"""Study only. Exact splitting and temperature reuse on the frozen 177-site Cu problem."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from atomx.scattering import closed_paths as cp
from atomx.scattering import debye
from atomx.scattering import real_space as rs
from scripts import excited_cu_score as foil
from scripts.cu_k_temperature import T
from scripts.tier2_cu_shells import sites

ROOT = Path(__file__).resolve().parents[1] / "exafs"


def inputs(archive):
    x, s = sites(8)
    with np.load(archive) as f:
        np.testing.assert_array_equal(foil.GRID, f["ip16_32_k"])
        d = np.stack(
            [f["ip16_32_p_" + k][:, :13] for k in ("1_0", "16_0", "16_2")], axis=1
        )[:, (s == 0).astype(int) + 2 * (s == 2)]
        return x, f["ip16_32_p"], d, f["ip16_32_electronic"] + f["ip16_32_core"]


def halves(x, d):
    """Factor paths at an interior vertex. Its single t belongs to the incoming half."""
    _, representatives, kind = np.unique(
        d.swapaxes(0, 1), axis=0, return_index=True, return_inverse=True
    )
    kind = kind.ravel()
    vectors = {}
    forward, backward = {}, {}
    catalog = []
    for path, mult in cp._classes(x, kind, 16, 6):
        pts = x[path]
        legs = np.roll(pts, -1, axis=0) - pts
        ids = [vectors.setdefault(tuple(v), len(vectors)) for v in legs]
        mid = len(path) // 2
        left = right = -1
        for j in range(mid):
            key = (left, ids[j], kind[path[j + 1]])
            left = forward.setdefault(key, len(forward))
        for j in range(len(path) - 1, mid - 1, -1):
            key = (right, ids[j], kind[path[(j + 1) % len(path)]])
            right = backward.setdefault(key, len(backward))
        catalog.append((len(path) - 2, mult, left, right, path))
    row, mult, left, right, paths = zip(*catalog, strict=True)
    return (
        np.asarray(list(vectors)),
        representatives,
        list(forward),
        list(backward),
        np.array(row),
        np.array(mult),
        np.array(left),
        np.array(right),
        paths,
    )


def evaluate(args):
    x, p, d, kappa = args
    vectors, reps, fwd, bwd, row, mult, left, right, paths = halves(x, d)
    distances = np.linalg.norm(x[:, None, :] - x, axis=2)
    unique, index = np.unique(distances, return_inverse=True)
    index = index.reshape(distances.shape)
    # Coefficients such that variance*2 and independent leg sum are linear in pair MSRD.
    coeff = np.zeros((len(paths), 2, len(unique)))
    lengths = np.zeros(len(paths))
    for i, path in enumerate(paths):
        nxt = np.roll(path, -1)
        lengths[i] = distances[path, nxt].sum()
        unit = (x[nxt] - x[path]) / distances[path, nxt, None]
        g = (np.roll(unit, 1, axis=0) - unit) / 2
        np.add.at(coeff[i, 0], index[path[:, None], path], -(g @ g.T))
        np.add.at(coeff[i, 1], index[path, nxt], 1.0)
    read = slice(1, 4)
    ell = np.repeat(np.arange(d.shape[2]), 2 * np.arange(d.shape[2]) + 1)
    a = np.empty((len(fwd), len(ell), 3), complex)
    b = np.empty((len(bwd), 3, len(ell)), complex)
    amplitudes = np.empty((len(paths), len(p)), complex)
    for i, u in enumerate(rs._translation_blocks(vectors, p, d.shape[2] - 1)):
        t = 0.5 * np.expm1(2j * d[i, reps][:, ell])
        for j, (previous, leg, site) in enumerate(fwd):
            incoming = u[leg, :, read] if previous < 0 else u[leg] @ a[previous]
            a[j] = t[site, :, None] * incoming
        for j, (previous, leg, site) in enumerate(bwd):
            b[j] = u[leg, read, :] if previous < 0 else (b[previous] * t[site]) @ u[leg]
        for start in range(0, len(row), 128):
            sl = slice(start, start + 128)
            amplitudes[sl, i] = np.einsum("pij,pji->p", b[right[sl]], a[left[sl]])
        amplitudes[:, i] *= np.exp(2j * d[i, 0, 1]) / 3
    amplitudes *= mult[:, None] * np.exp(-lengths[:, None] * kappa)

    def apply(temp):
        pair = debye.correlated_debye_msrd(unique, temperature_K=float(temp))
        damping = coeff @ pair
        if not np.isfinite(damping).all() or (damping < -1.0e-13).any():
            raise ValueError("invalid path variance")
        effects = np.exp(-damping[:, :, None] * p**2) * amplitudes.real[:, None, :]
        return np.stack([effects[row == j].sum(0) for j in range(5)])

    stats = dict(
        classes=np.bincount(row).tolist(),
        counts=np.bincount(row, weights=mult).astype(int).tolist(),
        vectors=len(vectors),
        forward=len(fwd),
        backward=len(bwd),
        pair_distances=len(unique),
        amplitude_bytes=amplitudes.nbytes,
    )
    return apply, stats


def benchmark(archive, work):
    args = inputs(archive)
    source = foil.sha256(archive)
    rec = json.loads((ROOT / "six_temperatures.json").read_text())
    if source != rec["source"]:
        raise ValueError("different phase archive")
    rs._translation_coefficients(12)
    meta = dict(
        source=source,
        code={
            p.name: foil.sha256(p)
            for p in map(Path, (__file__, cp.__file__, rs.__file__, debye.__file__))
        },
        times=[],
        loads=[],
        checks={},
    )
    # Two counterbalanced pairs with the identical full angular table prewarmed.
    for name in ("A", "B", "B", "A"):
        meta["loads"].append(os.getloadavg()[0])
        start = time.perf_counter()
        if name == "A":
            z = cp.closed_paths(*args, half_length_A=8, temperature_K=293, max_legs=6)
            result = np.stack([z["exact"], z["leg"]], axis=1)
        else:
            apply, stats = evaluate(args)
            result = apply(293)
        elapsed = time.perf_counter() - start
        meta["times"].append((name, elapsed))
        print(name, elapsed, os.getloadavg()[0], flush=True)
        if len(meta["times"]) == 1:
            ref = result
        else:
            np.testing.assert_allclose(result, ref, rtol=0, atol=1e-9)
        if name == "B":
            np.testing.assert_array_equal(z["count"], stats["counts"])
            np.testing.assert_array_equal(z["classes"], stats["classes"])
            meta["stats"] = stats
            meta["max_per_order_delta"] = float(np.max(abs(result - ref)))
            del apply
    start = time.perf_counter()
    apply, stats = evaluate(args)
    meta["prepare_s"] = time.perf_counter() - start
    warm = time.perf_counter()
    results = [apply(t) for t in T]
    meta["all_reweights_s"] = time.perf_counter() - warm
    meta["all_T_s"] = time.perf_counter() - start
    meta["loads"].append(os.getloadavg()[0])
    expected = np.loadtxt(ROOT / "six_temperatures.csv", delimiter=",", skiprows=1)
    for t, res in zip(T, results, strict=True):
        cache = work / ("cu8.npz" if t == 293 else f"temperatures/t{t}.npz")
        if foil.sha256(cache) != rec["temperatures"][str(t)]["leg_source"]:
            raise ValueError("wrong all-orders transfer cache")
        with np.load(cache) as f:
            chi = f["full"] + (res[:, 0] - res[:, 1]).sum(0)
        target = expected[expected[:, 0] == t]
        np.testing.assert_array_equal(target[:, 1], foil.GRID)
        diff = np.abs(np.column_stack([chi, res[:, 0].sum(0)]) - target[:, 2:4]).max(0)
        np.testing.assert_allclose(diff, 0, rtol=0, atol=1e-9)
        meta["checks"][str(t)] = diff.tolist()
    meta["timing_guard"] = max(meta["loads"]) <= 8
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    r = benchmark(a.archive, a.work)
    a.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
