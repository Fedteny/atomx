"""Isolated comparison from Cu electronic phases to frozen foil scores."""

import argparse
import json
import os
import resource
import time
from pathlib import Path

import fms_probe as fms
import numpy as np
import path_probe as paths

from atomx.scattering import closed_paths as cp
from atomx.scattering import debye
from atomx.scattering import real_space as rs
from scripts import cu_k_temperature as series
from scripts import excited_cu_score as foil
from scripts import tier2_cu_report as report
from scripts import tier2_cu_shells as shells


def calculate(args, target, arm):
    xyz, p, d, kappa = args

    def factor(k, r):
        return np.exp(
            -kappa[:, None] * r
            - k * k * debye.correlated_debye_msrd(r, temperature_K=293)
        )

    old = rs._propagators
    try:
        if arm == "B":
            rs._propagators = fms.fused
        z = rs.k_edge_chi(xyz, p, d, cubic=True, leg_factor=factor)
    finally:
        rs._propagators = old
    if arm == "A":
        q = cp.closed_paths(*args, half_length_A=8, temperature_K=293, max_legs=6)
        table = np.stack([q["exact"], q["leg"]], axis=1)
        counts = q["count"], q["classes"]
    else:
        apply, stats = paths.evaluate(args)
        table = apply(293)
        counts = stats["counts"], stats["classes"]
    chi = z.full + (table[:, 0] - table[:, 1]).sum(axis=0)
    return z, table, counts, chi, report.scores(chi, target)


def run(archive, work):
    meta = paths.ROOT / "six_temperatures.json"
    records = json.loads(meta.read_text())
    if foil.sha256(archive) != records["source"]:
        raise ValueError("wrong electronic source")
    args = paths.inputs(archive)
    target = series.targets(foil.ARCHIVE)[-1]
    expected = records["temperatures"]["293"]["atomx"]
    csv = paths.ROOT / "six_temperatures.csv"
    table = np.loadtxt(csv, skiprows=1, delimiter=",")
    reference = table[table[:, 0] == 293, 2]
    with np.load(work / "six.npz") as f:
        orders = np.stack([f["exact"], f["leg"]], axis=1)
        counts = f["count"], f["classes"]
    files = [archive, meta, csv, work / "six.npz", Path(__file__)]
    files.extend(
        Path(m.__file__)
        for m in [cp, rs, debye, paths, fms, report, series, shells, foil]
    )
    info = dict(
        hashes={p.name: foil.sha256(p) for p in files},
        affinity=sorted(os.sched_getaffinity(0)),
        runs=[],
    )
    rs._translation_coefficients(12)
    n = 2
    fms.project(
        np.zeros((n, n), complex),
        np.zeros((n, 1), dtype=int),
        np.zeros((1, n), dtype=np.int64),
        np.ones((1, n), complex),
        n,
    )
    base = None
    for arm in "ABBA":
        before = os.getloadavg()[0]
        cpu = time.process_time()
        start = time.perf_counter()
        z, q, count, chi, scores = calculate(args, target, arm)
        wall = time.perf_counter() - start
        ratio = (time.process_time() - cpu) / wall
        after = os.getloadavg()[0]
        if base is None:
            base = q, chi, scores
        np.testing.assert_array_equal(count, counts)
        errors = dict(
            orders=max(float(np.max(abs(q - x))) for x in [orders, base[0]]),
            single=float(np.max(abs(z.single - q[0, 0]))),
            chi=max(float(np.max(abs(chi - x))) for x in [reference, base[1]]),
            scores=max(
                abs(scores[k] - s[k]) for s in [expected, base[2]] for k in expected
            ),
        )
        if not all(x < 1e-9 for x in errors.values()) or not max(z.residual) <= 1e-9:
            raise ArithmeticError(errors)
        item = dict(
            arm=arm,
            seconds=wall,
            cpu_ratio=ratio,
            load=[before, after],
            guard=max(before, after) <= 8 and ratio >= 0.85,
            errors=errors,
            residual=float(max(z.residual)),
            scores=scores,
        )
        info["runs"].append(item)
        print(item, flush=True)
    info["maxrss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "output"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    opts.output.write_text(
        json.dumps(run(opts.archive, opts.work), indent=2, allow_nan=False) + "\n"
    )
