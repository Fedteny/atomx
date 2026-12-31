"""Independent open-boundary replacement of all L/M V^N open channels."""

import argparse
import json
import resource
import time
from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from atomx.methods import compact_poles as cp
from atomx.methods import neutral_df
from atomx.numerics.bspline import shell_exchange
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.shooting import dirac_coulomb
from atomx.properties.transitions import auger_exchange
from atomx.properties.transitions import open_poles as op
from docs.nist_mixed import channel
from docs.nist_next import aug, run
from docs.nist_p0 import compare
from docs.nist_spin import breit
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
GRIDS = {"base": (200, 40, 0.09), "fine": (200, 48, 0.07), "neutral": (160, 48, 0.07)}
LABELS = {
    "L1": "2s1/2",
    "L2": "2p1/2",
    "L3": "2p3/2",
    "M1": "3s1/2",
    "M2": "3p1/2",
    "M3": "3p3/2",
}
CHECK = ("M1", "3p3/2", "4p1/2", 2)
EDGES = (0, 0.001, 0.01, 0.04, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


def sources():
    return channel.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (
            Path(__file__).resolve(),
            *(
                Path(m.__file__).resolve()
                for m in (
                    op,
                    neutral_df,
                    aug,
                    dirac_coulomb,
                    auger_exchange,
                    shell_exchange,
                )
            ),
        )
    }


def neutral(name, ns):
    z, m, c = run.NEW[name]
    parent, method = run.kl._inputs(z, m, c, ns, False)
    if name == "Pd":
        method = replace(method, scf_damping=0.5, scf_damping_release_residual=1e-9)
    r = method.solve(
        z,
        parent,
        jj_configs=[run.kl.JJConfig(parent, 1.0)],
        ns=ns,
        use_physics_grid=False,
        r_max=75.0,
        tol=1e-9,
        orbital_tolerance=1e-8,
        max_iter=160,
    )
    ref = compare.read(channel.lm.ref.FROZEN)["cases"][name][f"v{ns}"]
    if (
        not r.converged
        or r.residual > 1e-9
        or r.solver_diagnostics["undamped_orbital_update_norm"] > 1e-8
        or r.orbital_energies != ref["eps_Ha"]
        or r.solver_diagnostics["_nuclear_profile"] != ref["nucleus"]
        or breit.spinor_hash(r.orbitals_by_subshell()) != ref["spinor_sha256"]
    ):
        raise ArithmeticError("neutral DF identity mismatch")
    cp.convol.ConvolCache(r._bsp_data).release_shared_banks()
    return r, ref["spinor_sha256"]


def mesh(radius, step):
    k = 11
    t = np.r_[
        np.zeros(k),
        np.geomspace(1e-6, 0.8, 105),
        np.linspace(0.8, radius - 0.25, 1 + int(np.ceil((radius - 1.05) / step)))[1:],
        np.linspace(radius - 0.25, radius, 33)[1:],
        np.full(k - 1, radius),
    ]
    return prepare_bspline_data(t, len(t) - k, k, n_gauss=16, kinetic_balance=True)


def vertices(shells, cache):
    """Store localized dual columns, never a dense radial four-index tensor."""
    basis = list(shells)
    allowed = cp.mbpt._allowed_k_range
    kappas = [-1] + [k for l in range(1, 12) for k in (l, -l - 1)]
    out = {}
    for h, label in LABELS.items():
        a = shells[label]
        table = {}
        for b in shells.values():
            for j in allowed(b.k, a.k):
                p, q = cp._potential(a, b, j, cache)
                for c in shells.values():
                    if b.e + c.e > a.e:
                        table[id(b), id(c), j] = np.r_[p @ c.p, q @ c.q]
        for i, l in combinations_with_replacement(basis, 2):
            b, c = shells[i], shells[l]
            threshold = b.e + c.e - a.e
            if threshold <= 0:
                continue
            for k in kappas:
                d = {
                    j: table[id(b), id(c), j]
                    for j in allowed(b.k, a.k)
                    if j in allowed(c.k, k)
                }
                x = {
                    j: table[id(c), id(b), j]
                    for j in allowed(c.k, a.k)
                    if j in allowed(b.k, k)
                }
                if not (d or x):
                    continue
                src = op.coupled_sources(b.k, c.k, a.k, k, d, x, i == l)
                if np.any(src):
                    out.setdefault(k, []).append(((h, i, l, k), threshold, src))
    return out


def compute(name, grid):
    start = time.perf_counter()
    fingerprint = sources()
    ns, radius, step = GRIDS[grid]
    r, spin = neutral(name, ns)
    ws = mesh(radius, step)
    orbitals, _, _, _, metric = aug.representation(r, ws, vertices=False)
    if max(metric.values()) > 1e-7:
        raise ArithmeticError(f"recheck bound representation {metric=}")
    shells = {
        s.label: cp.se._Shell(
            *np.split(orbitals[s.n, s.kappa], 2), s.kappa, r.orbital_energies[s.label]
        )
        for s in r.subshells
    }
    cache = cp.convol.ConvolCache(ws)
    groups = vertices(shells, cache)
    cache.release_shared_banks()
    print(
        "basis",
        name,
        grid,
        ws["ns"],
        metric,
        len(groups),
        time.perf_counter() - start,
        flush=True,
    )
    hs = neutral_df.fields(
        r.Z,
        r._nuclear_potential,
        list(shells.values()),
        sorted(groups),
        cache,
        stream=True,
    )
    rows = {key: [] for key in LABELS}
    checks = {}
    control = None
    for k, jobs in sorted(groups.items()):
        a, s = hs.pop(k)
        occ = [np.r_[v.p, v.q] for v in shells.values() if v.k == k]
        o = np.column_stack(occ) if occ else np.empty((len(a), 0))
        block = op.projected_block(ws, a, s, k, o)
        checks[str(k)] = dict(
            gram=block.gram,
            overlap=block.overlap,
            residual=block.backward_error,
            roots=len(block.energies),
            occupied=len(occ),
        )
        for key, t, src in jobs:
            h, i, l, _ = key
            pv, width, sea = block.evaluate(t, src)
            rows[h].append([i, l, k, pv, width, sea])
            if name == "Ba" and key == CHECK:
                control = op.dispersion(block, ws, a, s, o, src, t, EDGES, (16, 32))
                control["threshold_Ha"] = t
        print(
            k,
            len(jobs),
            time.perf_counter() - start,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
    if fingerprint != sources():
        raise RuntimeError("source drift")
    return dict(
        name=name,
        grid=grid,
        params=list(GRIDS[grid]),
        sources=fingerprint,
        ns=ws["ns"],
        spinor_sha256=spin,
        projection=metric,
        blocks=checks,
        rows=rows,
        control=control,
        elapsed_s=time.perf_counter() - start,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", choices=run.NEW)
    ap.add_argument("grid", choices=GRIDS)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    a.output.write_text(json.dumps(compute(a.name, a.grid), allow_nan=False) + "\n")
