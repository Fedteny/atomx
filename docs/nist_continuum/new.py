"""Calculate the preselected eight-line LM panel without loading line energies."""

import argparse
import json
import resource
import time
from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from atomx.methods import pair_transform as pt
from atomx.radial_state import native_radial_state
from docs.nist_continuum import ba
from docs.nist_mixed.outer import km
from docs.nist_next import aug, run
from docs.nist_spin import breit
from docs.non_xas import xes

cp = ba.cp
PANEL = {n: ("L2M1", "L3M1") for n in ("Ar", "Ca", "Zn")} | {"Kr": ("L1M3", "L1M2")}
TASKS = ("h120", "h160", "v160", "v200")


def sources():
    return ba.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (Path(__file__).resolve(), Path(pt.__file__).resolve())
    }


def holes(n):
    return tuple(dict.fromkeys(k for l in PANEL[n] for k in (l[:2], l[2:])))


def state(n, ns, h):
    z, m, c = xes.PANEL[n]
    parent, method = run.kl._inputs(z, m, c, ns, h is not None)
    s = [
        replace(
            x, occupation=x.occupation - int(h is not None and x.label == ba.LABELS[h])
        )
        for x in parent
    ]
    r = method.solve(
        z,
        s,
        jj_configs=[run.kl.JJConfig(s, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    diag = r.solver_diagnostics
    d = dict(
        residual=r.residual,
        update=diag["undamped_orbital_update_norm"],
        nucleus=diag["_nuclear_profile"],
        iterations=r.iterations,
        occupation={a.label: a.occupation for a in r.subshells},
        spinor_sha256=breit.spinor_hash(r.orbitals_by_subshell()),
        overlap=r.energy_components["max_same_kappa_overlap"],
    )
    ba.channel.lm.hold.state(d, m)
    if (
        not r.converged
        or d["overlap"] > 1e-7
        or (r._bsp_data["ns"], r._bsp_data["ksp"], r._bsp_data["ksq"]) != (ns, 11, 11)
        or d["occupation"] != {x.label: x.occupation for x in s}
    ):
        raise ArithmeticError("changed SCF")
    if h is not None:
        # The argument selects the jj vacancy sector. csf_for verifies actual occupation.
        op = breit.operators(r, "K" if h.endswith("1") else "L" + h[1], m * breit.U_ME)
        app = r.correction_application
        native = native_radial_state(r)
        occ, ws = list(native.occupied), native.correction_workspace()
        se = km.get_backend("shabaev").compute(occ, ws, z)
        b = r.energy_components["E_Breit"]
        if (
            set(se.per_orbital) != set(d["occupation"])
            or op["spinor_sha256"] != d["spinor_sha256"]
            or app.skipped
            or app.stage != "post_scf"
            or not abs(app.base_energy + b - r.total_energy) < 1e-9
        ):
            raise ValueError("correction mismatch")
        d.update(
            terms_Ha=dict(
                DF=app.base_energy, Breit=b, VP=km.compute_vp_energy(occ, ws, z)
            ),
            shabaev_Ha=se.E_SE,
            wk_Ha=km.compute_wk_vp_energy(occ, ws, z, method="fmn"),
            **op,
        )
    return r, d


def closed(index, shells, stacks, cache):
    """Closed 2h1p channels only. Avoid interpolation of any positive continuum."""
    h = shells[index]
    tables = cp._channels(h, shells, stacks, cache)
    ranks = cp.mbpt._allowed_k_range
    closed = scalar = 0.0
    for ib, ic in combinations_with_replacement(range(len(shells)), 2):
        b, c = shells[ib], shells[ic]
        t = b.e + c.e - h.e
        if t > 0:
            continue
        for k, (_, _, e) in stacks.items():
            d = {j: tables[ib, j, k][ic] for j in ranks(b.k, h.k) if j in ranks(c.k, k)}
            x = {j: tables[ic, j, k][ib] for j in ranks(c.k, h.k) if j in ranks(b.k, k)}
            if not d and not x:
                continue
            w = cp.se._weights(b.k, c.k, h.k, k, d, x, ib == ic)
            if not np.any(w):
                continue
            if np.any(abs(e - t) < 1e-10):
                raise ArithmeticError("discrete pole")
            closed += np.sum(w / (e - t))
            if (index == ib and c.k == k) or (index == ic and b.k == k):
                direct, exch = (d, x) if index == ib else (x, d)
                trace = cp.se._scalar(h.k, k, direct, exch, ib == ic)
                if np.any(trace > w + 1e-12):
                    raise ArithmeticError("trace exceeds total")
                scalar += np.sum(trace / (e - t))
    return float(closed), float(scalar)


def scattering(r, n, g):
    _, radius, step = ba.GRIDS[g]
    ws = ba.mesh(radius, step)
    orbitals, _, _, _, metric = aug.representation(r, ws, vertices=False)
    if max(metric.values()) > 1e-7:
        raise ArithmeticError(f"bound representation {metric=}")
    shells = {
        s.label: cp.se._Shell(
            *np.split(orbitals[s.n, s.kappa], 2), s.kappa, r.orbital_energies[s.label]
        )
        for s in r.subshells
    }
    cache = cp.convol.ConvolCache(ws)
    groups = {
        k: [x for x in jobs if x[0][0] in holes(n)]
        for k, jobs in ba.vertices(shells, cache).items()
    }
    groups = {k: v for k, v in groups.items() if v}
    cache.release_shared_banks()
    fields = ba.neutral_df.fields(
        r.Z,
        r._nuclear_potential,
        list(shells.values()),
        sorted(groups),
        cache,
        stream=True,
    )
    rows = {h: [] for h in holes(n)}
    checks = {}
    for k, jobs in sorted(groups.items()):
        h, s = fields.pop(k)
        occ = [np.r_[v.p, v.q] for v in shells.values() if v.k == k]
        o = np.column_stack(occ) if occ else np.empty((len(h), 0))
        block = ba.op.projected_block(ws, h, s, k, o)
        checks[str(k)] = dict(
            gram=block.gram,
            overlap=block.overlap,
            residual=block.backward_error,
            roots=len(block.energies),
            occupied=len(occ),
        )
        for (key, i, l, _), t, src in jobs:
            rows[key].append([i, l, k, *block.evaluate(t, src)])
    return dict(
        ns=ws["ns"],
        params=list(ba.GRIDS[g]),
        projection=metric,
        blocks=checks,
        rows=rows,
    )


def compute(n, task):
    ns = int(task[1:])
    if task.startswith("h"):
        return {k: state(n, ns, k)[1] for k in holes(n)}
    r, d = state(n, ns, None)
    d["eps_Ha"] = r.orbital_energies
    cache = cp.convol.ConvolCache(r._bsp_data)
    d["partial"] = {}
    for l in run.TASKS[task][1]:
        occ, stacks, gram = pt.virtual_basis(r, l, cache)
        pair = pt.particles([ba.LABELS[k] for k in holes(n)], occ, stacks, cache)
        terms = {}
        for k in holes(n):
            label = ba.LABELS[k]
            c, s = closed(list(occ).index(label), list(occ.values()), stacks, cache)
            terms[k] = dict(closed=c, scalar=s, particle=pair[label])
        d["partial"][str(l)] = dict(
            gram=gram,
            terms_Ha=terms,
            counts={str(k): len(t[2]) for k, t in stacks.items()},
        )
    cache.release_shared_banks()
    d["open"] = {g: scattering(r, n, g) for g, v in ba.GRIDS.items() if v[0] == ns}
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=PANEL)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    start = time.perf_counter()
    fingerprint = sources()
    result = compute(args.name, args.task)
    if fingerprint != sources():
        raise RuntimeError("source drift")
    data = dict(
        name=args.name,
        task=args.task,
        inputs=xes.PANEL[args.name],
        result=result,
        sources=fingerprint,
        elapsed_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    args.out.write_text(json.dumps(data, allow_nan=False) + "\n")
