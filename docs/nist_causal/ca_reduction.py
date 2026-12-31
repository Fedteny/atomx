"""Two-sided Ca continuum response. Keep open and closed matrix ledgers separate."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from atomx.properties.transitions import causal_decay as cd
from docs.nist_causal import ca_channels as hub
from docs.nist_dynamics import ca
from docs.nist_poles import ca_states


def sources():
    return hub.sources() | {
        str(p.relative_to(hub.ROOT)): hub.digest(p)
        for p in (Path(__file__).resolve(), Path(cd.__file__).resolve())
    }


def channels(state, groups, plans, radial, boxes, depth, name):
    """Generate amplitudes in CSF order with no threshold selection."""
    block = state["blocks"][name]
    n = block["sizes"][depth - 1]
    labels = np.array(block["labels"][:n])
    for (key, source, k), (order, table) in plans.items():
        if source.startswith("ref_"):
            mask = labels == source[4:]
            if not mask.any():
                continue
        elif source == name:
            mask = None
        else:
            continue
        sig, roots = groups[key]
        t, v = roots[depth]
        if len(t) == 0:
            continue
        values = np.stack([radial[k][col] for col in order])
        a = (table @ values).reshape(len(sig), -1, values.shape[-1])[:, :n]
        y = v.T @ a.reshape(len(sig), -1)
        yield key, k, boxes[k], mask, t, y.reshape(len(t), *a.shape[1:])


def reduce_block(state, groups, plans, radial, boxes, depth, name, original, *, replay):
    block = state["blocks"][name]
    n = block["sizes"][depth - 1]
    h = block["H"][:n, :n] / ca.EV
    e, x = np.linalg.eigh(h)
    if not np.max(abs(h @ x - x * e)) < 1e-10:
        raise ArithmeticError("bare parent residual")
    opened = np.zeros((2, n, n))
    terms = {k: np.zeros((n, n)) for k in range(3)}
    orders = {k: [0, 0, 0] for k in terms}
    for key, _, box, mask, t, y in channels(
        state, groups, plans, radial, boxes, depth, name
    ):
        p = None if mask is None else x[mask].T @ x[mask]
        a = x.T @ y if p is None else y
        count = orders[key[0]]
        for u, v in zip(t, a, strict=True):
            if not np.any(v):
                continue
            z = e + u
            count[0] += int((z > 0).sum())
            count[1] += int((z < 0).sum())
            count[2] += int(z[0] < 0 < z[-1])
            if z[-1] > 0:
                opened += box.matrix(z, v, spectator=p)
            if z[0] < 0:
                terms[key[0]] += cd.closed_shift(box, z, v, spectator=p)
    open_eV = x @ (opened * ca.EV) @ x.T
    closed_eV = np.stack([x @ (terms[k] * ca.EV) @ x.T for k in range(3)])
    full = open_eV.copy()
    full[0] += closed_eV.sum(axis=0)
    if (
        not np.max(abs(full - full.transpose(0, 2, 1))) < 1e-10
        or not np.linalg.eigvalsh(full[1])[0] > -1e-10
        or not np.max(abs(e - original["energy_Ha"])) < 1e-10
        or (
            replay
            and (
                not np.max(abs(open_eV[:, 0, 0] - original["moving"]["first_eV"]))
                < 1e-9
                or not sum(d[0] for d in orders.values()) == original["active"]
            )
        )
    ):
        raise ArithmeticError("failed open replay or matrix gate")
    report = dict(
        size=n,
        counts=orders,
        open_first_eV=open_eV[:, 0, 0].tolist(),
        closed_first_eV=closed_eV[:, 0, 0].tolist(),
        full_first_eV=full[:, 0, 0].tolist(),
        width_min_eV=np.linalg.eigvalsh(full[1])[0],
        open_change_eV=np.max(abs(open_eV[:, 0, 0] - original["moving"]["first_eV"])),
    )
    diag = ca.EV * sum(terms.values()).diagonal()
    report["closed_minmax_diag_eV"] = [diag.min(), diag.max()]
    if diag.max() > 1e-10:
        raise ArithmeticError("wrong closed energy sign")
    return open_eV, full, report


def compute(folder, key, row):
    timer = hub.clock()
    ns, hole = key.split("-")
    state = ca_states.get(folder, int(ns), hole)
    if state["info"]["spinor_sha256"] != row["signature"]:
        raise ValueError("parent snapshot drift")
    groups, legacy, plans = hub.load(folder, "angular-" + key, row["angular"])
    frozen = json.loads(hub.reference.OUT.read_bytes())["decay"]["channels"][key]
    values = {}
    reports = {}
    for grid, g in row["grids"].items():
        radial, boxes = hub.load(folder, f"{grid}-{key}", g["sha256"])
        if g["mesh"]["grid"] != frozen[grid]["mesh"]["grid"]:
            raise ValueError("mesh mismatch")
        for depth in (3,) if grid == "outer" else (3, 2):
            for prefix, plan in (("restricted_", legacy), ("", plans)):
                record = reports[f"{prefix}{grid}_{depth}"] = {}
                opened = {}
                both = {}
                for name in state["blocks"]:
                    before = frozen[grid]["records"][str(depth)][name]
                    a, b, d = reduce_block(
                        state,
                        groups,
                        plan,
                        radial,
                        boxes,
                        depth,
                        name,
                        before,
                        replay=bool(prefix),
                    )
                    record[name] = d
                    opened[name] = a
                    both[name] = b
                values[grid, depth, prefix + "open"] = opened
                values[grid, depth, prefix + "both"] = both
        print(key, grid, hub.timings(*timer), flush=True)
    sha = hub.store(folder, "parts-" + key, values)
    return dict(records=reports, sha256=sha, **hub.timings(*timer))


def run(folder):
    timer = hub.clock()
    src = sources()
    table = json.loads((folder / "channels-causal.json").read_bytes())
    if hub.sources() != table["sources"]:
        raise ValueError("channel source drift")
    with ProcessPoolExecutor(6) as pool:
        jobs = {
            pool.submit(compute, folder, key, table["channels"][key]): key
            for h in ("M3", "L3", "M1", "M2", "L2", "K", "L1")
            for n in (200, 160)
            for key in [f"{n}-{h}"]
        }
        rows = {jobs[j]: j.result() for j in as_completed(jobs)}
    if src != sources():
        raise ValueError("reduction source drift")
    d = dict(sources=src, table=table, parts=rows, **hub.timings(*timer))
    (folder / "parts.json").write_text(
        json.dumps(d, default=ca.old._scalar, allow_nan=False)
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
