"""Collect a single stage profile of the archived 293 K calculation."""

import argparse
import os
import resource
import time
from pathlib import Path

import numpy as np
from path_probe import inputs

from atomx.scattering import closed_paths as cp
from atomx.scattering import debye
from atomx.scattering import real_space as rs


def log(name, t):
    print(
        name,
        round(time.perf_counter() - t, 4),
        os.getloadavg()[0],
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


def original(args):
    return cp.closed_paths(*args, half_length_A=8, temperature_K=293, max_legs=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("work", type=Path)
    params = parser.parse_args()
    a = inputs(params.archive)
    x, p, d, c = a
    t = time.perf_counter()
    rs._translation_coefficients(12)
    log("angular_init", t)

    def factor(k, r):
        return np.exp(
            -c[:, None] * r - k * k * debye.correlated_debye_msrd(r, temperature_K=293)
        )

    import cProfile
    import pstats

    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.enable()
    z = rs.k_edge_chi(x, p, d, cubic=True, leg_factor=factor)
    prof.disable()
    log("FMS_profiled", t)
    print(
        z.channels,
        z.residual.max(),
        np.max(abs(z.full - np.load(params.work / "cu8.npz")["full"])),
        flush=True,
    )
    pstats.Stats(prof).strip_dirs().sort_stats("tottime").print_stats(12)
    t = time.perf_counter()
    q = original(a)
    log("paths_A1", t)
    print(
        q["classes"],
        np.max(abs(q["exact"] - np.load(params.work / "six.npz")["exact"])),
        flush=True,
    )
