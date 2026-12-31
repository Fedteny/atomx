"""All projected Ba double holes with simultaneous ionic and field matching."""

import argparse
import json
import os
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.properties.transitions import ionic_surface as ion
from docs.nist_dynamics import ba, coupled, score
from docs.non_xas import xes

base = ba.base
OUT = Path(__file__).with_suffix(".json")


def sources():
    return coupled.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in (
            Path(__file__).resolve(),
            Path(ion.__file__).resolve(),
            score.TABLE,
            coupled.OUT,
        )
    }


def fields(k, shells, cache, neutral):
    """Remove 2/Z from each electron in the common preconditioner."""
    from atomx.angular.coefficients import exchange_k_range, exchange_lambda

    n = cache.bsp_data["ns"]
    terms = {}
    avg = np.zeros_like(neutral)
    ranks = {}
    for label, a in shells.items():
        pp, qq = base.shell_exchange.direct_field(
            a.p[None, :], a.q[None, :], np.ones(1), cache
        )
        d = np.zeros_like(neutral)
        d[:n, :n] -= pp
        d[n:, n:] -= qq
        terms[label] = d
        for rank in exchange_k_range(k, a.k):
            ranks.setdefault(rank, []).append(label)
    cache.release_shared_banks()
    for rank, labels in sorted(ranks.items()):
        for label in labels:
            a = shells[label]
            p, q = a.p[None, :], a.q[None, :]
            weight = np.array([exchange_lambda(k, a.k, rank) / (4 * abs(k * a.k))])
            d = terms[label]
            d[:n, :n] += cache.exchange_from_orbitals(rank, "pppp", p, p, weight)
            d[n:, n:] += cache.exchange_from_orbitals(rank, "qqqq", q, q, weight)
            qp = cache.exchange_from_orbitals(rank, "qpqp", q, p, weight)
            d[n:, :n] += qp
            d[:n, n:] += qp.T
        cache.release_shared_banks()
    for label, d in terms.items():
        avg += d * (2 * abs(shells[label].k) / 56.0)
    for d in terms.values():
        d -= avg
        if not np.max(abs(d - d.T)) < 1e-10:
            raise ArithmeticError("non-Hermitian exchange")
    return neutral + 2 * avg, terms


def run(grid, kappas=None):
    start = perf_counter()
    cpu0 = sum(os.times()[:2])
    src = sources()
    ns, rad, step = base.GRIDS[grid]
    r, spin = base.neutral("Ba", ns)
    raw = r.orbitals_by_subshell()
    zs = {
        a.label: ba.CP.se._Shell(
            *raw[a.n, a.kappa][:2], a.kappa, r.orbital_energies[a.label]
        )
        for a in r.subshells
    }
    cache = ba.CP.convol.ConvolCache(r._bsp_data)
    jobs, meta = ba.targets(zs, cache)
    cache.release_shared_banks()
    ref = json.loads(score.gzip.decompress(score.ARCHIVE.read_bytes()))["Ba"][grid]
    if json.loads(json.dumps(meta)) != ref["targets"] or ref["spinor_sha256"] != spin:
        raise ValueError("target drift")
    ws = base.mesh(rad, step)
    x, _, _, _, err = base.aug.representation(r, ws, vertices=False)
    if max(err.values()) >= 1e-7:
        raise ArithmeticError("projection")
    shells = {
        a.label: ba.CP.se._Shell(*np.split(x[a.n, a.kappa], 2), a.kappa, zs[a.label].e)
        for a in r.subshells
    }
    cache = ba.CP.convol.ConvolCache(ws)
    vertex = ba.operators(shells, cache)
    chosen = sorted(jobs) if kappas is None else kappas
    hs = base.neutral_df.fields(
        r.Z, r._nuclear_potential, list(shells.values()), chosen, cache, stream=True
    )
    rows = []
    checks = []
    for k in chosen:
        t1 = perf_counter()
        h, s = hs.pop(k)
        h, changes = fields(k, shells, cache, h)
        occ = [np.r_[a.p, a.q] for a in shells.values() if a.k == k]
        o = np.column_stack(occ) if occ else np.empty((len(h), 0))
        block = base.op.projected_block(ws, h, s, k, o)
        print(grid, k, "init", perf_counter() - t1, flush=True)
        for key, j, pairs, _, _, _, _, d, u in jobs[k]:
            v = vertex(key, j, pairs, k)
            result = ion.response(block, d, u, v, pairs, changes)
            rows.append(
                dict(
                    hole=key, k=k, j2=j, count=len(d), open=int((d > 0).sum()), **result
                )
            )
            print(
                grid,
                k,
                key,
                j,
                len(d),
                result["steps"],
                np.array(result["actual"]) * score.EV,
                perf_counter() - t1,
                flush=True,
            )
            if key == "M1":
                ix = [
                    i
                    for i, (a, b) in enumerate(pairs)
                    if a in ("3p1/2", "3p3/2") and b in coupled.ion.SUBS
                ]
                if ix:
                    matrix = (u[ix] * d) @ u[ix].T
                    e, w = np.linalg.eigh(matrix)
                    check = ion.response(
                        block, e, w, v[:, ix], [pairs[i] for i in ix], changes
                    )
                    checks.append(dict(k=k, j2=j, **check))
        del changes
    if src != sources():
        raise ValueError("source drift")
    return dict(
        grid=grid,
        sources=src,
        spin=spin,
        projection=err,
        rows=rows,
        checks=checks,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:2]) - cpu0,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("grid", choices=base.GRIDS)
    p.add_argument("kappas", nargs="*", type=int)
    args = p.parse_args()
    tag = args.grid + "_" + "_".join(map(str, args.kappas))
    (args.folder / f"ba-{tag}.json").write_text(
        json.dumps(run(args.grid, args.kappas or None), allow_nan=False)
    )
