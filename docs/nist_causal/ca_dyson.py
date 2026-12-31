"""Full-matrix real-axis Ca Dyson diagnostics, independent of photon reduction."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from atomx.properties.transitions import causal_decay as cd
from docs.nist_causal import ca_channels as hub
from docs.nist_causal import ca_reduction as reduction
from docs.nist_dynamics import ca
from docs.nist_poles import ca_states


def sources():
    me = Path(__file__).resolve()
    return reduction.sources() | {str(me.relative_to(hub.ROOT)): hub.digest(me)}


def self_energy(batches, n, z, *, derivative=False):
    """Analytic matrix Σ(z) for a single energy on both external legs."""
    value = np.zeros((n, n), complex)
    for _, _, box, mask, t, y in batches:
        w = cd.retarded_weights(box, t + z, derivative=derivative)
        if mask is not None:
            value[mask, mask] += np.sum(w * y[:, 0, :] ** 2)
        else:
            # Contract each independent residual root in a batch, preserving
            # off-diagonal terms from the same daughter and Kramers channel.
            a = (y * w.real[:, None, :]) @ y.transpose(0, 2, 1)
            b = (y * w.imag[:, None, :]) @ y.transpose(0, 2, 1)
            value.real[:] += a.sum(axis=0)
            value.imag[:] += b.sum(axis=0)
    if np.max(abs(value - value.T)) > 1e-10:
        raise ArithmeticError("reciprocity")
    return (value + value.T) / 2


def tracked(h, reference):
    e, u = np.linalg.eigh(h)
    ov = (reference @ u) ** 2
    j = np.argmax(ov)
    if ov[j] <= 0.5:
        raise ArithmeticError("ambiguous state transport")
    return e[j], u[:, j]


def solve(h, batches, eq, reference):
    """Track one symmetric-shell eigenvector without changing CI space."""
    n = len(h)
    z = eq
    trace = []
    for _ in range(20):
        sigma = self_energy(batches, n, z)
        e, v = tracked(h + sigma.real, reference)
        d = self_energy(batches, n, z, derivative=True)
        derivative = v @ d @ v
        slope = 1 - derivative.real
        if not slope > 0:
            raise ArithmeticError("nonpositive Dyson slope")
        residual = np.linalg.norm((h + sigma.real) @ v - z * v)
        trace.append([z * ca.EV, float(v[0] ** 2), float(residual)])
        if residual < 1e-11:
            break
        z += (e - z) / slope
    else:
        raise ArithmeticError("unresolved real-axis root")
    # FD on the eigenvalue branch, within the same piecewise-linear cell.
    margins = []
    for _, _, box, _, t, _ in batches:
        q = t + z
        margins.extend([np.min(abs(q)), np.min(abs(box.nodes - q[:, None]))])
    margin = min(margins)
    step = min(1e-6, margin / 8)
    if step < 1e-12:
        raise ArithmeticError("unresolved finite-difference step")

    def eigen(x):
        return tracked(h + self_energy(batches, n, x).real, reference)[0]

    fd = (eigen(z + step) - eigen(z - step)) / (2 * step)
    width = -2 * v @ sigma.imag @ v
    # Off-shell optical identity with an imaginary probe (not a linewidth).
    eta = 0.01
    probe = self_energy(batches, n, z + 1j * eta)
    eye = np.eye(n)
    g = np.linalg.inv((z + 1j * eta) * eye - h - probe)
    loss = eta * eye - probe.imag
    optical = np.linalg.norm(-g.imag - g.conj().T @ loss @ g) / np.linalg.norm(g.imag)
    minimum = min(np.linalg.eigvalsh(-s.imag).min() for s in (probe, sigma))
    if minimum < -1e-10 or optical >= 1e-9:
        raise ArithmeticError("retarded optical theorem")
    return dict(
        size=n,
        trace=trace,
        parent_overlap=float((reference @ v) ** 2),
        symmetric_eV=eq * ca.EV,
        dyson_eV=z * ca.EV,
        dyson_minus_symmetric_eV=(z - eq) * ca.EV,
        derivative=[derivative.real, derivative.imag],
        Z=1 / slope,
        width_eV=width * ca.EV,
        linear_width_eV=width * ca.EV / slope,
        margin_Ha=margin,
        step_Ha=step,
        FD=fd,
        FD_error=abs(fd - derivative.real),
        minimum_loss_Ha=minimum,
        optical=optical,
    )


def worker(folder, key, grid, depth, d):
    timer = hub.clock()
    ns, hole = key.split("-")
    name = hub.MAIN[hole]
    row = d["table"]["channels"][key]
    state = ca_states.get(folder, int(ns), hole)
    groups, _, plans = hub.load(folder, "angular-" + key, row["angular"])
    radial, boxes = hub.load(folder, f"{grid}-{key}", row["grids"][grid]["sha256"])
    static = hub.load(folder, "parts-" + key, d["parts"][key]["sha256"])[
        grid, depth, "both"
    ][name]
    batches = list(reduction.channels(state, groups, plans, radial, boxes, depth, name))
    block = state["blocks"][name]
    n = block["sizes"][depth - 1]
    h = block["H"][:n, :n] / ca.EV
    dc_strength = np.linalg.eigh(h)[1][0] ** 2
    eq, u = np.linalg.eigh(h + static[0] / ca.EV)
    strengths = u[0] ** 2
    # All parent roots stay in H and Σ. Label enough independent probes
    # to account for 90% of the 4s² reference, including any tied weights.
    ids = np.argsort(-strengths)
    limit = strengths[ids[np.searchsorted(np.cumsum(strengths[ids]), 0.9)]]
    selected = ids[strengths[ids] >= limit - 1e-12]
    probes = []
    for j in selected:
        root = dict(static_index=int(j), strength=strengths[j])
        try:
            root.update(solve(h, batches, eq[j], u[:, j]))
        except ArithmeticError as ex:
            root["failure"] = str(ex)
        probes.append(root)
    info = dict(
        dc_max=dc_strength.max(),
        dc_unique=bool(dc_strength.max() > 0.5),
        static_max=strengths.max(),
        probes=probes,
        **hub.timings(*timer),
    )
    print(
        key,
        grid,
        depth,
        len(probes),
        [p.get("failure") for p in probes],
        info["wall_s"],
        flush=True,
    )
    return info


def run(folder):
    timer = hub.clock()
    src = sources()
    d = json.loads((folder / "parts.json").read_bytes())
    if d["sources"] != reduction.sources():
        raise ValueError("source drift")
    jobs = []
    for ns, grid, depth in (
        (200, "refined", 3),
        (200, "native", 3),
        (200, "refined", 2),
        (160, "refined", 3),
        (200, "outer", 3),
    ):
        for h in ("L3", "M3", "M1", "L2", "M2", "K", "L1"):
            if grid != "outer" or h in ("M2", "M3"):
                jobs.append((f"{ns}-{h}", grid, depth))
    with ProcessPoolExecutor(5) as pool:
        todo = {
            pool.submit(worker, folder, key, g, i, d): f"{key}-{g}-{i}"
            for key, g, i in jobs
        }
        data = {todo[j]: j.result() for j in as_completed(todo)}
    if src != sources():
        raise ValueError("source drift")
    archive = dict(
        sources=src,
        roots=data,
        parts_sha256=hub.digest(folder / "parts.json"),
        **hub.timings(*timer),
    )
    (folder / "dyson.json").write_text(
        json.dumps(archive, default=ca.old._scalar, allow_nan=False)
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
