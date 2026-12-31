"""Two fixed refinements of the entire L2, L3 and M1 neutral self energies."""

import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from docs.nist_mixed import outer, pv
from docs.nist_next import run
from docs.nist_spin import breit
from docs.non_xas import xes

LABELS = {"L2": "2p1/2", "L3": "2p3/2", "M1": "3s1/2"}


def sources():
    return pv.sources() | {"docs/nist_mixed/refine.py": xes.digest(Path(__file__))}


def solve(ns):
    start = time.perf_counter()
    before = sources()
    r = run.kl.neutral(*run.NEW["Ba"], ns)
    cache = outer.cp.convol.ConvolCache(r._bsp_data)
    occ, stacks, gram = outer.cp.virtual_basis(r, 11, cache)
    print(
        "basis",
        ns,
        time.perf_counter() - start,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )
    particle = outer.cp.particles(LABELS.values(), occ, stacks, cache)
    terms = {}
    for h, label in LABELS.items():
        values = outer.cp._holes(
            list(occ).index(label), list(occ.values()), stacks, cache
        )
        terms[h] = asdict(outer.cp.se.Pole(particle[label], *values))
    if sources() != before:
        raise RuntimeError("changed inputs")
    return dict(
        ns=ns,
        sources=before,
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        residual=r.residual,
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        gram=gram,
        counts={str(k): len(v[2]) for k, v in stacks.items()},
        terms_Ha=terms,
        wall_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(solve(int(sys.argv[1])), allow_nan=False) + "\n"
    )
