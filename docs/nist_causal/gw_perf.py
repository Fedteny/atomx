"""Paired whole-chain timing with only the radial vertex algorithm changed."""

import json
import os
import platform
import resource
from pathlib import Path
from unittest.mock import patch

import numpy as np

from docs.nist_causal import gw
from docs.non_xas import xes


def density(ref, i, ms, fields):
    return ref.density([(i, m) for m in ms]) @ fields.T


def compare(a, b):
    for key in ("mesh", "spinors", "basis", "ph", "poles", "screening"):
        if a[key] != b[key]:
            raise ValueError(key)
    diff = [abs(a[k] - b[k]) for k in ("eps", "sigma", "Z", "min_Z")]
    for method in ("tdhf", "bse", "tda"):
        for k in ("omega", "strength", "alpha", "fsum"):
            diff.append(float(np.max(np.abs(np.array(a[method][k]) - b[method][k]))))
    if max(diff) >= 1e-8:
        raise ArithmeticError("spectra differ")
    return max(diff)


if __name__ == "__main__":
    v = gw.bse.gw
    p = Path(__file__)
    d = dict(
        sha=xes.digest(p),
        sources=gw.sources(),
        platform=platform.platform(),
        cpus=sorted(os.sched_getaffinity(0)),
        loads=[],
        runs=[],
    )
    f = {"A": density, "B": v._vertices}
    for tag in "ABABBA" + "BAAB":
        d["loads"].append(os.getloadavg()[0])
        with patch.object(v, "_vertices", f[tag]):
            row = gw.run(2, 100, 5)
        if d["runs"]:
            print(tag, row["seconds"], compare(d["runs"][0][1], row), flush=True)
        d["runs"].append([tag, row])
    d["peak_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if d["sources"] != gw.sources():
        raise RuntimeError("changed source")
    p.with_suffix(".json").write_text(json.dumps(d, allow_nan=False) + "\n")
