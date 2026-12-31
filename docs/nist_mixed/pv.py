"""Resolve the Ba 3s removal self energy by individual open channels."""

import json
import resource
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.methods import compact_poles as cp
from docs.nist_mixed import outer
from docs.nist_next import run
from docs.nist_spin import breit
from docs.non_xas import xes


def sources():
    return outer.sources() | {"docs/nist_mixed/pv.py": xes.digest(Path(__file__))}


def extract(ns):
    start = time.perf_counter()
    source = sources()
    r = run.kl.neutral(*run.NEW["Ba"], ns)
    cache = cp.convol.ConvolCache(r._bsp_data)
    orbitals, stacks, gram = cp.virtual_basis(r, 11, cache)
    h = orbitals["3s1/2"]
    shells = list(orbitals.values())
    keys = list(orbitals)
    table = cp._channels(h, shells, stacks, cache)
    ranks = cp.mbpt._allowed_k_range
    rows = {}
    for ib, ic in combinations_with_replacement(range(len(shells)), 2):
        b, c = shells[ib], shells[ic]
        threshold = b.e + c.e - h.e
        if threshold <= 0:
            continue
        for k, (_, _, e) in stacks.items():
            d = {j: table[ib, j, k][ic] for j in ranks(b.k, h.k) if j in ranks(c.k, k)}
            x = {j: table[ic, j, k][ib] for j in ranks(c.k, h.k) if j in ranks(b.k, k)}
            if not d and not x:
                continue
            w = cp.se._weights(b.k, c.k, h.k, k, d, x, ib == ic)
            if not np.any(w):
                continue
            pos = e > 0
            pv, width = cp.se.box_pv(e[pos], w[pos], threshold)
            disc = np.sum(w[~pos] / (e[~pos] - threshold))
            j = int(np.searchsorted(e, threshold))
            sl = slice(max(j - 4, 0), j + 4)
            rows[f"{keys[ib]} {keys[ic]} {k}"] = dict(
                pv_eV=pv * HARTREE_EV,
                bound_eV=disc * HARTREE_EV,
                width_eV=width * HARTREE_EV,
                threshold_eV=threshold * HARTREE_EV,
                neighbors_eV=(e[sl] * HARTREE_EV).tolist(),
                weights_eV2=(w[sl] * HARTREE_EV**2).tolist(),
                bound_count=int(np.sum(~pos)),
            )
    if source != sources():
        raise RuntimeError("source drift")
    return dict(
        ns=ns,
        sources=source,
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        gram=gram,
        wall_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rows=rows,
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(extract(int(sys.argv[1])), allow_nan=False) + "\n"
    )
