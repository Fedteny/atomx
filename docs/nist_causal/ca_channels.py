"""Regenerate Ca continuum sources without the positive-threshold filter."""

import hashlib
import json
import os
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from docs.nist_causal import ca_angular
from docs.nist_dynamics import ca
from docs.nist_poles import ca as reference
from docs.nist_poles import ca_decay, ca_states

ROOT = ca.old.sat.ca.xes.ROOT
MAIN = dict(K="K1", L1="T1", L2="L1", L3="L3", M1="S1", M2="M1", M3="M3")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return reference.sources() | {
        str(p.relative_to(ROOT)): digest(p)
        for p in (
            reference.OUT,
            Path(__file__).resolve(),
            Path(ca_angular.__file__).resolve(),
            Path(ca_angular.cv.__file__).resolve(),
        )
    }


def store(folder, key, obj):
    payload = pickle.dumps(obj, protocol=5)
    (folder / key).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def load(folder, key, sha):
    """Load only this reproduction's private Python objects."""
    raw = (folder / key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("changed temporary payload")
    return pickle.loads(raw)


def timings(start, cpu):
    return dict(
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu,
        peak_KiB=max(
            resource.getrusage(who).ru_maxrss
            for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ),
    )


def clock():
    return perf_counter(), sum(os.times()[:4])


def work(folder, n, hole):
    timer = clock()
    state = ca_states.get(folder, n, hole)
    ws = ca_states.get(folder, n, "K")["ws"]
    r, groups = ca.residual(state, ws, hole)
    legacy, plans = ca_angular.angular_spaces(state, groups)
    ks = {key[2] for key in plans}
    d = dict(
        plans=len(plans),
        legacy=len(legacy),
        kappa=sorted(ks),
        signature=state["info"]["spinor_sha256"],
        grids={},
        roots={
            str(depth): sum(len(a[depth][0]) for _, a in groups.values())
            for depth in (2, 3)
        },
    )
    if d["roots"]["3"] != 176:
        raise ArithmeticError("incomplete residual space")
    block = state["blocks"][MAIN[hole]]
    d["angular"] = store(folder, f"angular-{n}-{hole}", (groups, legacy, plans))
    grids = ["refined", "native"]
    if n == 200 and hole in ("M2", "M3"):
        grids.append("outer")
    for g in grids:
        mesh = (
            ca_decay.outer_box(r, block, ks)
            if g == "outer"
            else ca.mesh(r, block, g == "refined", ks, hole)
        )
        radial = ca_decay.radial_map(mesh, plans)
        ws, _, ladders, info = mesh
        boxes = {k: ca_decay.orient(ws, *w)[0] for k, w in ladders.items()}
        if (
            set(radial) != ks
            or set(boxes) != ks
            or info["insertion"] >= 1e-8
            or info["gram"] >= 1e-7
        ):
            raise ArithmeticError("changed radial projection")
        data = store(folder, f"{g}-{n}-{hole}", (radial, boxes))
        d["grids"][g] = dict(mesh=info, sha256=data)
        del mesh, radial, ladders, boxes
        print(n, hole, g, timings(*timer), flush=True)
    return d | timings(*timer)


def run(folder):
    timer = clock()
    src = sources()
    states = json.loads((folder / "states.json").read_bytes())
    if src != sources() or states["sources"] != ca_states.sources():
        raise ValueError("state provenance changed")
    jobs = [
        (n, h) for h in ("M3", "M2", "M1", "L3", "L1", "L2", "K") for n in (200, 160)
    ]
    with ProcessPoolExecutor(6) as pool:
        index = {pool.submit(work, folder, n, h): f"{n}-{h}" for n, h in jobs}
        rows = {index[j]: j.result() for j in as_completed(index)}
    if src != sources():
        raise ValueError("channel source drift")
    d = dict(sources=src, states=states, channels=rows, **timings(*timer))
    (folder / "channels-causal.json").write_text(
        json.dumps(d, allow_nan=False, default=ca.old._scalar)
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
