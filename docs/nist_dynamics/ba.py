"""Frozen neutral spectator field and correlated ionic targets for six holes."""

import argparse
import hashlib
import json
import resource
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.properties.transitions import ionic_response as ir
from docs.nist_continuum import ba as base
from docs.nist_continuum import score as prior
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
REF = base.HERE / "ba.json"
CP = base.cp
LABELS = base.LABELS
MODES = ("free", "diag", "open", "full")


def sources():
    return prior.sources("ba") | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (Path(__file__).resolve(), Path(ir.__file__).resolve(), REF)
    }


def targets(zs, cache):
    banks = ir.ion(zs, cache)
    jobs = {}
    meta = []
    for key, lab in LABELS.items():
        h = zs[lab]
        for (j, parity), (states, v, err) in banks.items():
            ks = [
                k
                for k in range(-12, 12)
                if k
                and j in ir.allowed(h.k, k, False)
                and (ir.mb.l_of_kappa(k) + ir.mb.l_of_kappa(h.k)) % 2 == parity
            ]
            if not ks:
                continue
            idx = [i for i, pair in enumerate(states) if lab not in pair]
            if not idx:
                continue
            pairs = [states[i] for i in idx]
            t = np.array([zs[a].e + zs[b].e - h.e for a, b in pairs])
            x = v[np.ix_(idx, idx)]
            d, u, res = ir.rotate(t, x)
            e = t.copy()
            w = np.eye(len(t))
            pos = np.flatnonzero(t > 0)
            if pos.size:
                ep, wp, res_p = ir.rotate(t[pos], x[np.ix_(pos, pos)])
                e[pos] = ep
                w[np.ix_(pos, pos)] = wp
                res = max(res, res_p)
            diag = t - x.diagonal()
            meta.append(
                dict(
                    hole=key,
                    j2=j,
                    parity=parity,
                    pairs=pairs,
                    kappas=ks,
                    free=t.tolist(),
                    diag=diag.tolist(),
                    full=d.tolist(),
                    open=e.tolist(),
                    hermitian=err,
                    residual=res,
                    matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                )
            )
            for k in ks:
                jobs.setdefault(k, []).append((key, j, pairs, t, diag, e, w, d, u))
    return jobs, meta


def operators(shells, cache):
    @lru_cache(None)
    def columns(h, b, k):
        p, q = CP._potential(shells[h], shells[b], k, cache)
        return np.column_stack([np.r_[p @ c.p, q @ c.q] for c in shells.values()])

    labels = tuple(shells)

    def src(key, j, pairs, k):
        name = LABELS[key]
        h = shells[name].k

        def table(a, b):
            return {
                r: columns(name, a, r)[:, labels.index(b)]
                for r in ir.mb._allowed_k_range(shells[a].k, h)
                if r in ir.mb._allowed_k_range(shells[b].k, k)
            }

        x = np.zeros((cache.bsp_data["ns"] * 2, len(pairs)))
        for i, (a, b) in enumerate(pairs):
            x[:, i] = ir.pair_elements(
                shells[a].k, shells[b].k, h, k, table(a, b), table(b, a), a == b
            )[j]
        return x * np.sqrt((j + 1) / (2 * abs(h)))

    return src


def run(name, grid):
    st = perf_counter()
    signature = sources()
    ns, radius, step = base.GRIDS[grid]
    r, spin = base.neutral(name, ns)
    raw = r.orbitals_by_subshell()
    zs = {
        a.label: CP.se._Shell(
            *raw[a.n, a.kappa][:2], a.kappa, r.orbital_energies[a.label]
        )
        for a in r.subshells
    }
    native = CP.convol.ConvolCache(r._bsp_data)
    jobs, meta = targets(zs, native)
    native.release_shared_banks()
    print(
        name,
        grid,
        "targets",
        len(meta),
        max(len(x["pairs"]) for x in meta),
        perf_counter() - st,
        flush=True,
    )
    ws = base.mesh(radius, step)
    orbitals, _, _, _, metric = base.aug.representation(r, ws, vertices=False)
    if max(metric.values()) > 1e-7:
        raise ArithmeticError("projection")
    shells = {
        s.label: CP.se._Shell(
            *np.split(orbitals[s.n, s.kappa], 2), s.kappa, zs[s.label].e
        )
        for s in r.subshells
    }
    cache = CP.convol.ConvolCache(ws)
    hs = base.neutral_df.fields(
        r.Z,
        r._nuclear_potential,
        list(shells.values()),
        sorted(jobs),
        cache,
        stream=True,
    )
    vertex = operators(shells, cache)
    blocks = {}
    rows = []
    for k, tasks in sorted(jobs.items()):
        h, s = hs.pop(k)
        occ = [np.r_[v.p, v.q] for v in shells.values() if v.k == k]
        o = np.column_stack(occ) if occ else np.empty((len(h), 0))
        block = base.op.projected_block(ws, h, s, k, o)
        blocks[str(k)] = dict(
            gram=block.gram,
            overlap=block.overlap,
            residual=block.backward_error,
            occupied=len(occ),
            roots=len(block.energies),
        )
        for key, j, pairs, t, diag, e, w, d, u in tasks:
            source = vertex(key, j, pairs, k)
            amps = block.vectors.T @ source
            row = dict(k=k, hole=key, j2=j)
            for mode, ts, op in (
                ("free", t, None),
                ("diag", diag, None),
                ("open", e, w),
                ("full", d, u),
            ):
                a = amps if op is None else amps @ op
                values = ir.response(block, ts, a)
                row[mode] = dict(
                    total=values.sum(axis=0).tolist(),
                    positive=values[ts > 0].sum(axis=0).tolist(),
                    norm=float(np.sum(a * a)),
                    open=int((ts > 0).sum()),
                    roots=len(ts),
                )
            rows.append(row)
        print(
            k,
            len(tasks),
            perf_counter() - st,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            flush=True,
        )
    if signature != sources():
        raise RuntimeError("source drift")
    return dict(
        name=name,
        grid=grid,
        spinor_sha256=spin,
        sources=signature,
        projection=metric,
        blocks=blocks,
        targets=meta,
        rows=rows,
        wall_s=perf_counter() - st,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=base.run.NEW)
    p.add_argument("grid", choices=base.GRIDS)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.name, a.grid), allow_nan=False) + "\n")
