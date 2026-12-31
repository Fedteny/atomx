"""Prepare the unchanged DF states and Hamiltonians for both Ca grids."""

import hashlib
import json
import os
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from docs.nist_dynamics import ca


def sources():
    root = ca.old.sat.ca.xes.ROOT
    return ca.sources() | {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            Path(__file__).resolve(),
            Path(ca.__file__).resolve(),
            Path(ca.__file__).with_suffix(".json").resolve(),
        )
    }


def compute(n, h, folder):
    state = ca.old.build(n, h)
    original = ca.baseline()["cases"][str(n)]["states"][h]
    for key in ("spinor_sha256", "grid_sha256", "occupation"):
        if state["info"][key] != original[key]:
            raise ValueError(f"changed {n} {h} {key}")
    path = folder / f"state-{n}-{h}"
    payload = pickle.dumps(state, protocol=5)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def run(folder):
    start = perf_counter()
    cpu0 = sum(os.times()[:4])
    src = sources()
    with ProcessPoolExecutor(4) as pool:
        jobs = {
            f"{n}-{h}": pool.submit(compute, n, h, folder)
            for h in ("K", "M3", "L3", "M1", "N1", "M2", "L1", "L2", "neutral")
            for n in (200, 160)
        }
        hashes = {k: j.result() for k, j in jobs.items()}
    if src != sources():
        raise ValueError("state source drift")
    d = dict(
        sources=src,
        hashes=hashes,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu0,
        peak_worker_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    (folder / "states.json").write_text(json.dumps(d))
    print(d["wall_s"], d["cpu_s"])


def get(folder, n, h):
    """Only load locally generated intermediates from this run's private folder."""
    d = json.loads((folder / "states.json").read_bytes())
    payload = (folder / f"state-{n}-{h}").read_bytes()
    if (
        d["sources"] != sources()
        or hashlib.sha256(payload).hexdigest() != d["hashes"][f"{n}-{h}"]
    ):
        raise ValueError("state mismatch")
    return pickle.loads(payload)


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
