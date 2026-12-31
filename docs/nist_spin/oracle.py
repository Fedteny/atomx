"""Check the point-nucleus SE operator against independent QEDMOD v7 potgen files."""

import argparse
import json
from math import factorial
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

from atomx.constants import C
from atomx.corrections.qedmod import get_backend
from atomx.numerics.radial_workspace import make_grid_workspace
from docs.non_xas.xes import PANEL, digest

CHANNELS = (-1, 1, -2, 2, -3)
HERE = Path(__file__).resolve().parent


def probes(r, z, k):
    """Two normalized radial test spinors per κ, with Q=(P'+κP/r)/(2c)."""
    m = k + 1 if k > 0 else -k
    out = []
    for scale, node in ((0.8, 0.0), (0.45, 0.65)):
        b, t = scale * z / m, node * z / m
        large = np.array([0.0, 1.0, -t, 0.0])
        small = np.array([m + k, -b - t * (m + 1 + k), t * b, 0.0]) / (2 * C)
        density = np.convolve(large, large) + np.convolve(small, small)
        norm = sum(
            a * factorial(j) / (2 * b) ** (j + 1)
            for j, a in enumerate(density, 2 * m - 2)
        )
        factor = r ** (m - 1) * np.exp(-b * r) / np.sqrt(norm)
        out.append(
            tuple(
                factor * np.polynomial.polynomial.polyval(r, v) for v in (large, small)
            )
        )
    return np.asarray(out)


def read_fortran(path, z):
    """Convert rV and ru to V and u, change Q sign, contract in dr."""
    src = path.read_text().replace("D+", "E+").replace("D-", "E-").splitlines()
    n = int(src[0].split()[0])
    if (
        float(src[1].split()[0]) != z
        or tuple(map(int, src[2].split())) != CHANNELS
        or [row.split()[0] for row in src if "knucl" in row] != ["0"]
    ):
        raise ValueError("expected point QEDMOD output for requested Z")
    loc = np.loadtxt(src[4 : 4 + n])
    r = loc[:, 1]
    start = next(i for i, row in enumerate(src) if "ns_proj" in row)
    count = int(src[start].split()[0])
    levels = [
        tuple(map(int, row.split()[:5])) for row in src[start + 1 : start + 1 + count]
    ]
    channels = [
        (level, ell, 2 * abs(k) - 1, k)
        for k in CHANNELS
        for ell in (k if k > 0 else -k - 1,)
        for level in range(ell + 1, 4)
    ]
    if levels != [(i, *channel) for i, channel in enumerate(channels, 1)]:
        raise ValueError("unexpected projection manifold")
    kappa = np.array([row[-1] for row in levels])
    start = next(i for i, row in enumerate(src) if "Matrix Dab" in row) + 1
    matrix = np.loadtxt(src[start : start + count**2])
    indices = np.array([(i + 1, j + 1) for i in range(count) for j in range(count)])
    if not np.array_equal(matrix[:, :2], indices) or not np.all(np.isfinite(matrix)):
        raise ValueError("malformed projector matrix")
    d = matrix[:, 2].reshape(count, count)
    starts = [
        (i, int(row.split("=")[1].split()[0]))
        for i, row in enumerate(src)
        if "ni=" in row
    ]
    if [idx for _, idx in starts] != list(range(1, count + 1)):
        raise ValueError("misordered projector functions")
    tables = [np.loadtxt(src[i + 1 : i + 1 + n]) for i, _ in starts]
    if (
        r[0] <= 0
        or not np.all(np.diff(r) > 0)
        or any(
            not (
                np.array_equal(row[:, 0], np.arange(1, n + 1))
                and np.isfinite(row).all()
            )
            for row in [loc, *tables]
        )
    ):
        raise ValueError("malformed radial grid")
    u = np.array([row[:, 1:].T for row in tables])
    u[:, 1, :] *= -1
    out = {}
    for j, k in enumerate(CHANNELS):
        p = probes(r, z, k)
        mask = kappa == k
        local = simpson((p[:, None] * p[None, :]).sum(axis=2) * loc[:, 2 + j] / r, x=r)
        overlaps = simpson((p[:, None] * u[None, mask]).sum(axis=2) / r, x=r)
        out[str(k)] = (local + overlaps @ d[np.ix_(mask, mask)] @ overlaps.T).tolist()
    return out


def matrices(z):
    # Independent log-radius quadrature, well beyond both tails.
    x = np.linspace(-24.0, np.log(100.0), 6001)
    r = np.exp(x) / z
    ws = make_grid_workspace(r, r * (x[1] - x[0]))
    waves = [(p, q, k) for k in CHANNELS for p, q in probes(r, z, k)]
    full = get_backend("shabaev").radial_matrix(waves, ws, z)
    kappa = np.array([k for p, q, k in waves])
    if np.any(full[kappa[:, None] != kappa]):
        raise ArithmeticError("cross-channel SE coupling")
    return {
        str(k): full[2 * i : 2 * i + 2, 2 * i : 2 * i + 2]
        for i, k in enumerate(CHANNELS)
    }


def errors(z, ref):
    blocks = matrices(z)
    return {
        k: float(np.linalg.norm(a - ref[k]) / np.linalg.norm(ref[k]))
        for k, a in blocks.items()
    }


def create(directory, *, limits=False):
    result = {}
    for z in (3, 54, 92, 120) if limits else [x[0] for x in PANEL.values()]:
        path = directory / f"z{z}.dat"
        blocks = read_fortran(path, z)
        result[str(z)] = dict(sha256=digest(path), block_Ha=blocks)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--limits", action="store_true")
    args = ap.parse_args()
    ref = create(args.directory, limits=args.limits)
    args.output.write_text(json.dumps(ref, indent=2, allow_nan=False) + "\n")
    for z, entry in ref.items():
        print(z, errors(int(z), entry["block_Ha"]), flush=True)
