"""Paired Ne finite-space regressions. Measure neutral DF through three real poles."""

import json
import os
import resource
import time

import numpy as np

from atomx.methods.mbpt_transitions import mbpt2_orbital_energy_shift
from docs.nist_p0 import kl

CAP = 4.0
LIMIT = 8.0


def sample(batched):
    load = os.getloadavg()[0]
    cpu = time.process_time()
    start = time.perf_counter()
    r = kl.neutral("Ne", 120)
    middle = time.perf_counter()
    if batched:
        rows, counts, _ = kl.se.removal_poles(
            r, kl.LABELS.values(), lmax=2, ceiling=CAP, continuum=False
        )
        values = [p.particle + p.closed + p.open_pv for p in rows.values()]
    else:
        counts = None
        values = [
            mbpt2_orbital_energy_shift(
                r, x, virtual_kappas=(-1, 1, -2, 2, -3), energy_window_au=CAP
            )
            for x in kl.LABELS.values()
        ]
    end = time.perf_counter()
    result = dict(
        batched=batched,
        load1=load,
        wall_s=end - start,
        after_df_s=end - middle,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        counts=counts,
        values_Ha=values,
        spinor=kl.breit.spinor_hash(r.orbitals_by_subshell()),
    )
    print(json.dumps(result), flush=True)
    return result


def run():
    warm = [sample(b) for b in (False, True)]
    measured = [sample(b) for b in (False, True, True, False) * 2]
    for entry in warm + measured:
        if entry["spinor"] != warm[0]["spinor"]:
            raise ValueError("different neutral state")
        np.testing.assert_allclose(
            entry["values_Ha"], warm[0]["values_Ha"], rtol=0, atol=1e-9
        )
    summary = {"load_gate": max(x["load1"] for x in measured) < LIMIT}
    for key in ("wall_s", "after_df_s"):
        summary[key] = [
            float(np.median([x[key] for x in measured if x["batched"] == b]))
            for b in (False, True)
        ]
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run()
