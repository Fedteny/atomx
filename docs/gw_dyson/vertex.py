"""Independent two-sideband finite-field control of the GW insertion."""

import argparse
import json
import os
import resource
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.angular.coefficients import reduced_C_jj
from atomx.methods import gw_vertex as vertex
from atomx.methods import gw_vertex_columns as reduced
from atomx.methods import rpa
from atomx.methods import spinor_gw as gw
from atomx.methods import spinor_sigma as sigma
from docs.gw_dyson import atomic
from docs.nist_causal import gw as parent
from docs.non_xas import xes


def reference(radius, roots=3, ns=60):
    target = [parent.Subshell(n=1, kappa=-1, occupation=2)]
    result = parent.DFSolver(
        2,
        target,
        ns=ns,
        ks=11,
        jj_configs=[parent.JJConfig(target, 1.0)],
        exchange="hf",
        exchange_contraction="orbital",
        nuclear="fermi",
        nuclear_mass_number=4,
        r_max=radius,
        core_hole_stationary=True,
        include_breit=False,
        include_qed=False,
    ).solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    return result, gw.reference(result, lmax=1, roots=roots)


def _floquet_states(e, m, occupied, source, transfer, h):
    """Right/left states in the doubled one-body space; m blocks stay distinct."""
    n = len(e)
    eps = np.empty(2 * n, complex)
    u = np.zeros((2 * n, 2 * n), complex)
    occ = np.zeros(2 * n, int)
    for k in np.unique(m):
        index = np.flatnonzero(m == k)
        dim = len(index)
        H = np.diag(e[index])
        d = h * source[np.ix_(index, index)]
        hh = np.block([[H, d], [d, H - transfer * np.eye(dim)]])
        if transfer.imag:
            values, basis = np.linalg.eig(hh)
        else:
            values, basis = np.linalg.eigh(hh)
        order = np.argsort(values.real)
        rows = np.r_[index, index + n]
        eps[rows] = values[order]
        u[np.ix_(rows, rows)] = basis[:, order]
        occ[rows[: 2 * sum(occupied[index])]] = 1
    if np.linalg.cond(u) > 10 or max(eps.real[occ == 1]) >= min(eps.real[occ == 0]):
        raise ArithmeticError("unresolved Floquet subspaces")
    return eps, u, np.linalg.inv(u), occ


def finite(ref, radial, two_m, z, transfer, source, h, *, nodes):
    """Differentiation oracle. One adjacent harmonic suffices at first order."""
    states = vertex._states(ref)
    ids, _, m = states
    n = len(ids)
    if n > 50:
        raise MemoryError("sideband control is limited to 50 magnetic states")
    e = ref.energies[ids]
    occ = (ids < ref.nocc).astype(int)
    eps, u, ui, f = _floquet_states(e, m, occ, source, transfer, h)
    ext = [vertex.labels(ref).index((x, two_m)) for x in radial]
    magnetic = np.tile(m, 2)
    total = np.zeros((2, len(ext), len(ext)), complex)
    for q in vertex._channels(m, two_m):
        i, j = np.nonzero(m[:, None] - m[None, :] == q)
        v = vertex._bare(ref, states, i, j)
        a, b = np.nonzero(
            (magnetic[:, None] - magnetic[None, :] == q) & (f[:, None] != f[None, :])
        )
        if not len(a):
            continue
        weight = f[b] - f[a]
        gap = eps[a] - eps[b]
        ai, bj = (np.ix_(i, a), np.ix_(j, b))
        # Measure the original harmonic and the first sideband. The
        # incoming potential acts on both copies of the original states.
        o0 = u[ai] * ui[np.ix_(b, j)].T
        o1 = u[np.ix_(i + n, a)] * ui[np.ix_(b, j)].T
        b0 = ui[np.ix_(a, i)] * u[bj].T + ui[np.ix_(a, i + n)] * u[np.ix_(j + n, b)].T
        b1 = ui[np.ix_(a, i + n)] * u[bj].T
        l0, l1 = v @ o0, v @ o1
        coupling = b0 @ l0 + b1 @ l1
        rows = np.concatenate([np.flatnonzero(i == r) for r in ext])
        ms = np.flatnonzero(m == two_m - q)
        shape = (len(ext), len(ms), len(ext), len(ms))
        right = b0 @ v[:, rows]
        for nu, c in vertex._contour(nodes):
            # Re-invert the dielectric and electron propagators at finite h.
            y = np.linalg.solve(np.diag((nu - gap) / weight) - coupling, right)
            g = ui[:, ms] / (z - nu - eps[:, None])
            for t, (left, green) in enumerate(((l0, u[ms + n] @ g), (l1, u[ms] @ g))):
                w = (left[rows] @ y).reshape(shape)
                total[t] += c * np.einsum("iajb,ab->ij", w, green)
    return total


def sources():
    return atomic.sources() | {
        str(path.relative_to(xes.ROOT)): xes.digest(path)
        for path in (
            Path(__file__).resolve(),
            *(Path(m.__file__).resolve() for m in (vertex, reduced, sigma)),
        )
    }


def _controls(radius, roots, lmax, z, transfer, nodes, fields):
    r, ref = reference(radius, roots)
    if lmax != 1:
        ref = gw.reference(r, lmax=lmax, roots=roots)
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    radial = (0, *(ref.keys.index(p) for p, _ in pairs))
    d = vertex.dipole(ref)
    # Complete s1/2 block, including signed off-diagonal elements.
    s = tuple(i for i, (_, k) in enumerate(ref.keys) if k == -1)
    charge = vertex.axial(ref, s, 1, z, transfer, np.eye(len(d)), nodes=nodes)
    a = sigma.matrix(ref, s, z)
    ward = (
        (a.sigma - sigma.matrix(ref, s, z + transfer).sigma) / transfer
        if transfer
        else -a.derivative
    )
    errors = dict(
        sigma=float(abs(charge.sigma - a.sigma).max()),
        ward=float(abs(charge.correction - ward).max()),
        density_screening=float(abs(charge.screening).max()),
    )
    if max(errors.values()) >= 1e-9:
        raise ArithmeticError(errors)
    obs = vertex.axial(ref, radial, 1, z, transfer, d, nodes=nodes)
    both = np.stack((obs.line, obs.screening))
    checks = []
    for h in fields:
        plus, minus = (
            finite(ref, radial, 1, z, transfer, d, b, nodes=nodes) for b in (h, -h)
        )
        error = abs((plus - minus) / (2 * h) - both).max(axis=(1, 2))
        checks.append(dict(h=h, max_error=error.tolist()))
    if fields and max(checks[-1]["max_error"]) >= 1e-8:
        raise ArithmeticError(checks)
    ids = [vertex.labels(ref).index((i, 1)) for i in radial]
    out = dict(
        ns=60,
        ks=11,
        radius=radius,
        roots=roots,
        lmax=lmax,
        magnetic=len(d),
        gram=ref.gram,
        z=z,
        u=[transfer.real, transfer.imag],
        nodes=nodes,
        keys=[ref.keys[i] for i in radial],
        bare=d[ids[1:], ids[0]].tolist(),
        ward=errors,
        finite=checks,
        line_screening_real=both[:, 1:, 0].real.tolist(),
        line_screening_imag=both[:, 1:, 0].imag.tolist(),
    )
    if np.isrealobj(transfer):
        order, line, screening = reduced.columns(ref, z, transfer, nodes=nodes, tile=2)
        if pairs != order:
            raise ValueError("different radial order")
        scale = np.array(
            [reduced_C_jj(k, -1, 1) / reduced._c(k, -1, 1) for (_, k), _ in pairs]
        )
        difference = abs(np.stack((line, screening)) - both[:, 1:, 0] * scale).max(
            axis=1
        )
        if max(difference) >= 1e-9:
            raise ArithmeticError(difference)
        out["reduction_max_error"] = difference.tolist()
    return out


def _column(ref, pairs, vector, z, u):
    data = []
    previous = None
    for nodes in (96, 128):
        start = perf_counter()
        order, line, screening = reduced.columns(ref, z, u, nodes=nodes)
        if pairs != order:
            raise ValueError("different radial order")
        value = np.stack((line, screening))
        row = dict(
            nodes=nodes,
            seconds=perf_counter() - start,
            norm=np.linalg.norm(value, axis=1).tolist(),
            projection=(value @ vector).tolist(),
        )
        if previous is not None:
            error = abs(value - previous).max(axis=1)
            if max(error) > 1e-8:
                raise ArithmeticError(error)
            row.update(
                max_change=error.tolist(),
                projection_change=((value - previous) @ vector).tolist(),
                columns=value.tolist(),
            )
        data.append(row)
        previous = value
    return data


def _production(row):
    r = parent.parent(2, 100)
    ref = gw.reference(r, lmax=5)
    stamp = sha256(repr(ref.keys).encode())
    for value in (ref.spinors, ref.energies, r._bsp_data["tp"]):
        stamp.update(value.tobytes())
    block = row["coherent"]
    x, y = np.array(block["x"]), np.array(block["y"])
    if (
        stamp.hexdigest() != row["spinors"]
        or sha256(x.tobytes() + y.tobytes()).hexdigest() != block["amplitudes"]
    ):
        raise ValueError("different orbitals or neutral amplitudes")
    pairs = tuple(rpa.ph_pairs_for(ref.occupied, ref.virtuals, 2, -1))
    orbitals = dict(zip(ref.keys, ref.spinors, strict=True))
    d = rpa._dipole_vector(pairs, orbitals, ref.cache.bsp_data)
    z = row["charged"]["energy"]
    result = []
    for i in (1, 3):
        u = block["omega"][i]
        dx, dy = d @ x[:, i], d @ y[:, i]
        if abs((2 / 3) * u * (dx + dy) ** 2 - block["strength"][i]) > 1e-12:
            raise ValueError("inconsistent transition operator")
        forward = _column(ref, pairs, x[:, i], z, u)
        backward = _column(ref, pairs, y[:, i], z + u, -u)
        contribution = np.array(forward[-1]["projection"]) + backward[-1]["projection"]
        result.append(
            dict(
                index=i,
                z=z,
                u=u,
                bare=[dx, dy],
                forward=forward,
                backward=backward,
                ratio=(contribution / (dx + dy)).tolist(),
            )
        )
    return dict(
        mesh=row["mesh"],
        spinors=row["spinors"],
        amplitudes=block["amplitudes"],
        gram=ref.gram,
        radial=len(ref.keys),
        pairs=pairs,
        bright=result,
    )


def run(path):
    start = perf_counter()
    before = sources()
    load = os.getloadavg()[0]
    data = json.loads(path.read_text())
    if data["sources"] != atomic.sources():
        raise ValueError("stale atomic inputs")
    (row,) = [r for r in data["cases"] if r["mesh"] == [2, 100, 5]]
    controls = [
        _controls(8.0, 3, 1, z, u, 48, (1e-4, 1e-5))
        for z, u in ((-0.45, 0.0), (-0.45, 0.17j), (-0.85, 0.75))
    ]
    controls.extend(
        _controls(75.0, n, k, -0.85, 0.75, 48, ()) for n, k in ((3, 1), (2, 2), (1, 3))
    )
    production = _production(row)
    if before != sources():
        raise ValueError("source changed during replay")
    return dict(
        controls=controls,
        production=production,
        sources=before,
        seconds=perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        loads=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--atomic", type=Path, default=Path(__file__).with_name("atomic.json")
    )
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.atomic), allow_nan=False) + "\n")
