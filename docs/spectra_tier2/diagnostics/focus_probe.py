"""One frozen four-leg path under conditional transverse bending, no spectrum fit."""

import argparse
import json
from pathlib import Path

import numpy as np
import path_probe as paths
from scipy.integrate import quad
from scipy.special import roots_laguerre
from scipy.stats import ncx2

from atomx.constants import BOHR_RADIUS_M
from atomx.scattering import debye
from atomx.scattering import real_space as rs
from scripts import cu_k_lapw as lapw
from scripts import excited_cu_score as foil


def overlap(r, diameter, variance):
    # For X Gaussian per axis, |R + X|² / var has a noncentral chi-square law.
    prob = ncx2.cdf(diameter**2 / variance, 3, r * r / variance)

    def density(x):
        return (
            x
            * (
                np.exp(-((x - r) ** 2) / (2 * variance))
                - np.exp(-((x + r) ** 2) / (2 * variance))
            )
            / (r * np.sqrt(2 * np.pi * variance))
        )

    value, err = quad(density, 0, diameter, epsabs=1e-13, epsrel=1e-13)
    if err > 1e-9 or not abs(value - prob) < 1e-9:
        raise ArithmeticError("radial distribution check")
    return float(prob)


def wave(r, bends, p, d, decay, rotate=False):
    # Each row describes 0 -> (x,0,R) -> (0,0,2R) -> (x,0,R) -> 0.
    forward = np.column_stack([bends, np.zeros(len(bends)), np.full(len(bends), r)])
    across = forward * np.array([-1, 1, 1])
    legs = np.stack([forward, across, -across, -forward], axis=1)
    if rotate:
        legs = legs @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    length = np.linalg.norm(legs, axis=2)
    if np.any(length < 2 * lapw.RMT * BOHR_RADIUS_M * 1e10):
        raise ValueError("overlapping on-path sites")
    ell = np.repeat(np.arange(13), 2 * np.arange(13) + 1)
    read = slice(1, 4)
    result = np.empty((len(bends), len(p)), complex)
    for i, blocks in enumerate(rs._translation_blocks(legs.reshape(-1, 3), p, 12)):
        t = 0.5 * np.expm1(2j * d[i][:, ell])
        u = blocks.reshape(len(bends), 4, len(ell), len(ell))
        z = u[:, 0, :, read]
        for j, site in enumerate([1, 2, 1], 1):
            v = u[:, j, read, :] if j == 3 else u[:, j]
            z = v @ (t[site, :, None] * z)
        result[:, i] = np.trace(z, axis1=-2, axis2=-1) * np.exp(2j * d[i, 0, 1]) / 3
    return result * np.exp(-length.sum(axis=1)[:, None] * decay)


def run(archive):
    xyz, p, delta, decay = paths.inputs(archive)
    rec = json.loads((paths.ROOT / "six_temperatures.json").read_text())
    if foil.sha256(archive) != rec["source"]:
        raise ValueError("archive identity")
    r = np.linalg.norm(xyz[1])
    (j,) = np.flatnonzero(np.all(xyz == 2 * xyz[1], axis=1))
    d = delta[:, [0, 1, j]]
    diameter = 2 * lapw.RMT * BOHR_RADIUS_M * 1e10
    args = p, d, decay
    origin = wave(r, [0], *args)[0]
    check = wave(r, [0, 0.1], *args, rotate=True)
    rot = float(np.max(abs(wave(r, [0, 0.1], *args) - check)))
    if not rot < 1e-9:
        raise ArithmeticError("rotation")
    files = [
        archive,
        Path(__file__),
        *(Path(m.__file__) for m in [paths, lapw, rs, debye]),
    ]
    out = dict(
        hashes={x.name: foil.sha256(x) for x in files},
        r_A=r,
        diameter_A=diameter,
        rotation_error=rot,
    )

    def average(var, n):
        nodes, weights = roots_laguerre(n)
        return weights @ wave(r, np.sqrt(2 * var * nodes), *args)

    zero = float(np.max(abs(average(0, 8) - origin)))
    if not zero < 1e-9:
        raise ArithmeticError("zero displacement")
    out["zero_error"] = zero
    k = foil.GRID
    for temp in (11, 293):
        ms, ms2 = debye.correlated_debye_msrd(np.array([r, 2 * r]), temperature_K=temp)
        # Var(X1 | X2=0) with Xi=u_i-u_0, Cov(X1,X2)=Var(X2)/2 by symmetry.
        var = ms - ms2 / 4
        q8 = average(var, 8)
        q16 = average(var, 16)
        diff = float(np.max(abs(q16 - q8)))
        if not diff < 1e-9:
            raise ArithmeticError(diff)

        def relative(z):
            return float(
                np.linalg.norm((k**2 * z.real)[k >= 7])
                / np.linalg.norm((k**2 * origin.real)[k >= 7])
            )

        out[str(temp)] = dict(
            pair_variance_A2=ms,
            overlap_probability=overlap(r, diameter, ms),
            transverse_variance_per_axis_A2=var,
            refinement=diff,
            high_k_change=relative(q16 - origin),
            high_k_norm_ratio=relative(q16),
            chi=q16.real.tolist(),
        )
    out["unbent_chi"] = origin.real.tolist()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    opts.output.write_text(
        json.dumps(run(opts.archive), indent=2, allow_nan=False) + "\n"
    )
