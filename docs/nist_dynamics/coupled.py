"""Ba M1, all 3p 4d donors, outgoing p, f and h waves."""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.properties.transitions import coupled_surface as cs
from docs.nist_dynamics import ba, ion, score
from docs.nist_p0 import compare
from docs.non_xas import xes

base = ion.BASE
OUT = ba.HERE / "coupled.json"
KAPPAS = (1, -2, 3, -4, 5)


def sources():
    return ion.sources() | {
        str(p.relative_to(xes.ROOT)): xes.digest(p)
        for p in [Path(__file__).resolve(), Path(cs.__file__).resolve(), ion.OUT]
    }


def run(grid):
    t0 = perf_counter()
    source = sources()
    ns, radius, step = base.GRIDS[grid]
    r, spin = base.neutral("Ba", ns)
    raw = r.orbitals_by_subshell()
    native = ba.CP.convol.ConvolCache(r._bsp_data)
    shells = {
        a.label: ba.CP.se._Shell(
            *raw[a.n, a.kappa][:2], a.kappa, r.orbital_energies[a.label]
        )
        for a in r.subshells
    }
    jobs, _ = ba.targets(shells, native)
    ionic = ba.ir.ion({k: shells[k] for k in ("3p1/2", "3p3/2", *ion.SUBS)}, native)
    native.release_shared_banks()
    ws = base.mesh(radius, step)
    x, _, _, _, errors = base.aug.representation(r, ws, vertices=False)
    if max(errors.values()) >= 1e-7:
        raise ArithmeticError("projection")
    states = {
        a.label: ba.CP.se._Shell(
            *np.split(x[a.n, a.kappa], 2), a.kappa, shells[a.label].e
        )
        for a in r.subshells
    }
    cache = ba.CP.convol.ConvolCache(ws)
    fields = base.neutral_df.fields(
        r.Z, r._nuclear_potential, list(states.values()), KAPPAS, cache, stream=True
    )
    vertex = ba.operators(states, cache)
    records = []
    for k in KAPPAS:
        h, s = fields.pop(k)
        occ = [np.r_[a.p, a.q] for a in states.values() if a.k == k]
        o = np.column_stack(occ) if occ else np.empty((len(h), 0))
        blocks = {}
        for key, j, pairs, t, diag, _, _, _, _ in jobs[k]:
            if key != "M1":
                continue
            ix = [
                i
                for i, (a, b) in enumerate(pairs)
                if a in ("3p1/2", "3p3/2") and b in ion.SUBS
            ]
            if not ix:
                continue
            sub = [pairs[i] for i in ix]
            original = vertex(key, j, sub, k)
            states_j, interaction, _ = ionic[j, 1]
            indices = [states_j.index(pair) for pair in sub]
            release = np.diag(t[ix]) - interaction[np.ix_(indices, indices)]
            np.testing.assert_allclose(release.diagonal(), diag[ix], rtol=0, atol=1e-10)
            for pair in sub:
                if pair in blocks:
                    continue
                donors = [states[v] for v in pair]
                p, q = [np.stack([getattr(a, c) for a in donors]) for c in ("p", "q")]
                pp, qq = base.shell_exchange.direct_field(p, q, np.ones(2), cache)
                f = h.copy()
                n = ws["ns"]
                f[:n, :n] -= pp
                f[n:, n:] -= qq
                for a in donors:
                    f += base.auger_exchange.exchange_block(ws, cache, k, a.k, a.p, a.q)
                    cache.release_shared_banks()
                blocks[pair] = base.op.projected_block(ws, f, s, k, o)
            channels = [blocks[pair] for pair in sub]

            def calc(mat, channels=channels, s=s, original=original):
                return [
                    x * score.EV
                    for x in cs.coupled_response(channels, s, mat, original, 2)
                ]

            test = [i for i, pair in enumerate(sub) if pair[0] == "3p1/2"]
            control = None
            if test:
                sub_t = release[np.ix_(test, test)]
                if np.any(np.tril(sub_t, -1)):
                    raise ArithmeticError("forbidden mixing")
                control = calc(sub_t, [channels[i] for i in test], s, original[:, test])
            records.append(
                dict(
                    k=k,
                    j2=j,
                    pairs=sub,
                    control=control,
                    release_eV=(release * score.EV).tolist(),
                    diag=calc(np.diag(diag[ix])),
                    full=calc(release),
                )
            )
            print(grid, k, j, records[-1]["full"], flush=True)
    if source != sources():
        raise ValueError("code drift")
    return dict(
        sources=source,
        spin=spin,
        grid=grid,
        rows=records,
        wall_s=perf_counter() - t0,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def replay(cases):
    ref = compare.read(ion.OUT)
    rows = {}
    sums = {}
    for g in ("base", "fine"):
        d = cases[g]
        z = rows[g] = {(a["k"], a["j2"]): a for a in d["rows"]}
        if (
            set(z)
            != {
                (1, 0),
                (1, 2),
                (-2, 2),
                (-2, 4),
                (3, 4),
                (3, 6),
                (-4, 6),
                (-4, 8),
                (5, 8),
            }
            or len(d["rows"]) != 9
            or d["grid"] != g
            or d["sources"] != sources()
            or d["spin"] != ref["cases"][g]["spin"]
            or not 0 < d["peak_KiB"] < 4 * 1024**2
            or not d["wall_s"] > 0
        ):
            raise ValueError("changed channels or inputs")
        for (_k, j), row in z.items():
            pairs = [
                [a, b]
                for a, ka in [("3p1/2", 1), ("3p3/2", -2)]
                for b, kb in zip(ion.SUBS, (2, -3), strict=True)
                if j in ba.ir.allowed(ka, kb, False)
            ]
            if row["pairs"] != pairs or not all(
                np.isfinite(row[key]).all() and row[key][1] >= 0
                for key in ("diag", "full")
            ):
                raise ValueError("wrong channel or width")
        sums[g] = {
            m: np.sum([r[m] for r in z.values()], axis=0).tolist()
            for m in ("diag", "full")
        }
        check = np.sum(
            [r["control"] for (k, j), r in z.items() if k in (3, -4) and r["control"]],
            axis=0,
        )
        np.testing.assert_allclose(
            check, ref["report"]["sums_eV"][g]["ion"]["diag"], rtol=0, atol=0.001
        )
    change = max(
        abs(t - u)
        for key, v in rows["fine"].items()
        for m in ("diag", "full")
        for t, u in zip(v[m], rows["base"][key][m], strict=True)
    )
    return dict(total_eV=sums, max_mesh_eV=change)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("grid", choices=("base", "fine"), nargs="?")
    a = p.parse_args()
    if a.grid:
        (a.folder / f"{a.grid}.json").write_text(
            json.dumps(run(a.grid), allow_nan=False)
        )
    else:
        if a.folder:
            cases = {g: compare.read(a.folder / f"{g}.json") for g in ("base", "fine")}
            OUT.write_text(
                json.dumps(dict(cases=cases, report=replay(cases)), allow_nan=False)
                + "\n"
            )
        d = compare.read(OUT)
        if replay(d["cases"]) != d["report"]:
            raise ValueError("report drift")
        print(d["report"])
