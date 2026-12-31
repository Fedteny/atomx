"""Energy-resolved Ca parent matrices in the unchanged DC expansion."""

import hashlib
import json
import os
import pickle
import resource
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.properties.transitions import parent_energy as pe
from docs.nist_dynamics import ca
from docs.nist_poles import ca_states


def sources():
    root = ca.old.sat.ca.xes.ROOT
    return ca_states.sources() | {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__).resolve(), Path(pe.__file__).resolve())
    }


def project(state, groups):
    # Static filtering would remove newly opened channels. Restrict only
    # by the maximum actual bare CI root, keeping entire daughter blocks.
    bounds = ca.threshold_checks(state, groups)
    high = {
        d: max(b[1] for b in bounds[str(d)]["initial_bounds_Ha"].values())
        for d in (2, 3)
    }
    shifted = {
        key: (sig, {d: (t + high[d], v) for d, (t, v) in rows.items()})
        for key, (sig, rows) in groups.items()
    }
    return ca.plans(state, shifted)


def radial_map(mesh, plans):
    ws, waves, ladders, _ = mesh
    cache = ca.se.ConvolCache(ws)
    radial = defaultdict(dict)
    try:
        triples = defaultdict(set)
        for (_, _, k), (order, _) in plans.items():
            for h, a, b, j in order:
                triples[h, a, j].add((b, k))
        for (h, a, j), pairs in triples.items():
            p, q = ca.cp._potential(
                ca.se._Shell(*waves[h], h[1], 0.0),
                ca.se._Shell(*waves[a], a[1], 0.0),
                j,
                cache,
            )
            for b, k in pairs:
                u, v, _, _ = ladders[k]
                radial[k][h, a, b, j] = waves[b][0] @ p @ u + waves[b][1] @ q @ v
    finally:
        cache.release_shared_banks()
    return radial


def orient(ws, u, v, measure, gram):
    # Propagate the standing-wave gauge by overlap in the inner 1 bohr.
    # The same sign multiplies both components and every transition.
    core = ws["t"][ws["ks"] : ws["ns"] + ws["ks"]] <= 1.0
    phi = np.vstack((u[core], v[core]))
    phi /= np.linalg.norm(phi, axis=0)
    ov = np.sum(phi[:, :-1] * phi[:, 1:], axis=0)
    phase = np.r_[1.0, np.cumprod(np.sign(ov))]
    return pe.LinearDensity(measure.e, phase), ov


def contract(state, groups, plans, mesh):
    ws, waves, ladders, info = mesh
    radial = radial_map(mesh, plans)
    boxes = {k: orient(ws, *val) for k, val in ladders.items()}
    parts = {}
    records = {}
    for depth in (2, 3):
        systems = {}
        gauges = {}
        for name, b in state["blocks"].items():
            n = b["sizes"][depth - 1]
            h = b["H"][:n, :n] / ca.EV
            energy, x = np.linalg.eigh(h)
            if not np.max(abs(h @ x - x * energy)) < 1e-10:
                raise ArithmeticError("parent residual")
            labels = np.array(b["labels"][:n])
            projectors = {
                label: x[labels == label].T @ x[labels == label]
                for label in set(labels)
            }
            systems[name] = (energy, x, projectors)
            gauges[name] = dict(
                energy_Ha=energy.tolist(),
                active=0,
                new=0,
                lost=0,
                edge=0,
                minimum_Ha=1e9,
            )
        tags = ("moving", "fixed") if depth == 3 else ("moving",)
        blocks = {
            tag: {
                name: np.zeros((2, len(e), len(e)))
                for name, (e, x, p) in systems.items()
            }
            for tag in tags
        }
        for (key, source, k), (order, table) in plans.items():
            sig, all_roots = groups[key]
            t, v = all_roots[depth]
            spectator = source.startswith("ref_")
            radial_values = np.stack([radial[k][col] for col in order])
            amp = (table @ radial_values).reshape(len(sig), -1, radial_values.shape[1])
            box = boxes[k][0]
            for name, (energy, x, projectors) in systems.items():
                if spectator:
                    op = projectors.get(source[4:])
                    if op is None:
                        continue
                    a = amp
                elif name == source:
                    op = None
                    a = x.T @ amp[:, : len(x)]
                else:
                    continue
                keep = np.flatnonzero(t + max(energy[-1], 0) > 0)
                if not len(keep):
                    continue
                transformed = v[:, keep].T @ a.reshape(len(sig), -1)
                channels = transformed.reshape(len(keep), *a.shape[1:])
                record = gauges[name]
                for i, y in zip(keep, channels, strict=True):
                    if not np.any(y):
                        continue
                    kinetic = energy + t[i]
                    opened = kinetic > 0
                    record["active"] += int(opened.sum())
                    record["new"] += int(opened.sum()) if t[i] <= 0 else 0
                    record["lost"] += int((~opened).sum()) if t[i] > 0 else 0
                    record["edge"] += int(np.sum(opened & (kinetic < box.nodes[0])))
                    if np.any(opened):
                        record["minimum_Ha"] = min(
                            record["minimum_Ha"], kinetic[opened].min()
                        )
                        blocks["moving"][name] += box.matrix(kinetic, y, spectator=op)
                    if "fixed" in blocks and t[i] > 0:
                        blocks["fixed"][name] += box.matrix(
                            np.full(len(x), t[i]), y, spectator=op
                        )
        for tag, values in blocks.items():
            data = {}
            for name, (_, x, _) in systems.items():
                g = x @ (ca.EV * values[name]) @ x.T
                if (
                    not np.max(abs(g - g.transpose(0, 2, 1))) < 1e-10
                    or not np.linalg.eigvalsh(g[1])[0] > -1e-10
                ):
                    raise ArithmeticError("matrix closure")
                data[name] = g
                gauges[name][tag] = dict(
                    first_eV=g[:, 0, 0].tolist(),
                    width_min_eV=np.linalg.eigvalsh(g[1])[0],
                    sha256=hashlib.sha256(g.tobytes()).hexdigest(),
                )
            parts[tag, depth] = data
        records[str(depth)] = gauges
    return parts, dict(
        mesh=info,
        records=records,
        first_energy_Ha={str(k): b.nodes[0] for k, (b, _) in boxes.items()},
    )


def outer_box(r, block, ks):
    """Extend M₂,₃ with the same 600 bohr Coulomb mesh as M₁."""
    rr, holder, change = ca.previous.refined(r, dict(blocks={"K1": block}, info={}))
    rr, waves, delta = ca.extend(rr, holder["blocks"]["K1"]["waves"], True)
    ws = rr._bsp_data
    cache = ca.se.ConvolCache(ws)
    try:
        ladders = {
            k: ca.positive(k, h, s, ws, waves)
            for k, h, s in ca.ionic_fields(rr, waves, ks, cache)
        }
    finally:
        cache.release_shared_banks()
    info = dict(
        ns=ws["ns"],
        insertion=max(change, delta),
        grid=ca.old.sat.grid_hash(ws),
        gram=max(x[-1] for x in ladders.values()),
        counts={str(k): len(row[2].e) for k, row in ladders.items()},
    )
    return ws, waves, ladders, info


def solve(folder, n, h):
    start = perf_counter()
    state = ca_states.get(folder, n, h)
    ws = ca_states.get(folder, n, "K")["ws"]
    r, groups = ca.residual(state, ws, h)
    plans, ks = project(state, groups)
    print(n, h, "plan", len(plans), ks, perf_counter() - start, flush=True)
    data = {}
    info = {}
    for grid, dense in (("native", False), ("refined", True)):
        mesh = ca.mesh(r, next(iter(state["blocks"].values())), dense, ks, h)
        data[grid], info[grid] = contract(state, groups, plans, mesh)
        print(n, h, grid, perf_counter() - start, flush=True)
        del mesh
    if n == 200 and h in ("M2", "M3"):
        mesh = outer_box(r, next(iter(state["blocks"].values())), ks)
        data["outer"], info["outer"] = contract(state, groups, plans, mesh)
        print(n, h, "outer", perf_counter() - start, flush=True)
    info.update(
        wall_s=perf_counter() - start,
        peak_worker_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    payload = pickle.dumps(data, protocol=5)
    (folder / f"channel-{n}-{h}").write_bytes(payload)
    info["sha256"] = hashlib.sha256(payload).hexdigest()
    return info


def run(folder):
    start = perf_counter()
    cpu = sum(os.times()[:4])
    src = sources()
    data = {}
    for count, holes in ((4, ("L3", "L2", "K", "L1")), (2, ("M3", "M2", "M1"))):
        with ProcessPoolExecutor(count) as pool:
            jobs = {
                f"{n}-{h}": pool.submit(solve, folder, n, h)
                for h in holes
                for n in (200, 160)
            }
            data.update({k: j.result() for k, j in jobs.items()})
    if src != sources():
        raise ValueError("decay source drift")
    d = dict(
        sources=src,
        channels=data,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu,
        peak_worker_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )
    (folder / "channels.json").write_text(
        json.dumps(d, default=ca.old._scalar, allow_nan=False)
    )
    print(d["wall_s"], d["cpu_s"])


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
