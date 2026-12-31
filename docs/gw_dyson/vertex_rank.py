"""Expand the internal angular space at a strictly fixed optical probe."""

import argparse
import json
import os
import resource
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.methods import gw_vertex_columns, rpa, spinor_gw
from docs.gw_dyson import vertex
from docs.nist_causal import gw
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent


def sources():
    return vertex.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (Path(__file__).resolve(), HERE / "vertex.json")
    }


def _common(ref):
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    orbitals = dict(zip(ref.keys, ref.spinors, strict=True))
    return pairs, rpa._dipole_vector(pairs, orbitals, ref.cache.bsp_data)


def run():
    start = perf_counter()
    before = sources()
    load = os.getloadavg()[0]
    data = json.loads((HERE / "vertex.json").read_text())
    if data["sources"] != vertex.sources():
        raise ValueError("stale projected columns")
    base = data["production"]
    archive = json.loads((HERE / "atomic.json").read_text())
    if archive["sources"] != vertex.atomic.sources():
        raise ValueError("stale atomic archive")
    (row,) = [r for r in archive["cases"] if r["mesh"] == base["mesh"]]
    mode = row["coherent"]
    x, y = np.array(mode["x"]), np.array(mode["y"])
    if sha256(x.tobytes() + y.tobytes()).hexdigest() != base["amplitudes"]:
        raise ValueError("different neutral states")
    parent = gw.parent(2, 100)
    small, large = (spinor_gw.reference(parent, lmax=l) for l in (5, 6))
    n = len(small.keys)
    if (
        small.keys != large.keys[:n]
        or not np.array_equal(small.spinors, large.spinors[:n])
        or not np.array_equal(small.energies, large.energies[:n])
    ):
        raise ValueError("old subspace changed")
    stamp = sha256(repr(small.keys).encode())
    for v in (small.spinors, small.energies, parent._bsp_data["tp"]):
        stamp.update(v.tobytes())
    if stamp.hexdigest() != base["spinors"]:
        raise ValueError("different radial reference")
    pairs, d = _common(small)
    more, other = _common(large)
    if (
        more != pairs
        or json.loads(json.dumps(more)) != base["pairs"]
        or not np.array_equal(d, other)
    ):
        raise ValueError("different probe")
    states = []
    for state in base["bright"]:
        i, z, u = state["index"], state["z"], state["u"]
        if z != row["charged"]["energy"] or u != mode["omega"][i]:
            raise ValueError("different energies")
        probe = d @ (x[:, i] + y[:, i])
        if abs(probe - sum(state["bare"])) > 1.0e-13:
            raise ValueError("different optical amplitude")
        projection = np.zeros(2)
        result = dict(index=i)
        for name, source, a, b in (
            ("forward", x[:, i], z, u),
            ("backward", y[:, i], z + u, -u),
        ):
            t = perf_counter()
            saved = state[name][-1]
            order, line, screening = gw_vertex_columns.columns(
                large, a, b, nodes=saved["nodes"]
            )
            if order != pairs:
                raise ValueError("different output ordering")
            change = np.stack((line, screening)) - np.array(saved["columns"])
            projection += change @ source
            result[name] = dict(seconds=perf_counter() - t, delta=change.tolist())
        result.update(
            delta_ratio=(projection / probe).tolist(),
            ratio=(projection / probe + state["ratio"]).tolist(),
        )
        states.append(result)
    if sources() != before:
        raise ValueError("sources changed")
    return dict(
        sources=before,
        spinors=base["spinors"],
        amplitudes=base["amplitudes"],
        probe=sha256(d.tobytes()).hexdigest(),
        lmax=large.lmax,
        radial=len(large.keys),
        gram=large.gram,
        bright=states,
        seconds=perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(json.dumps(run(), allow_nan=False) + "\n")
