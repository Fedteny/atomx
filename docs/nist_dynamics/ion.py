"""Charged outgoing-wave control of Ba 3s -> (3p1/2 4d) + f."""

import argparse
import json
import math
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import C_SQ, C
from docs.nist_dynamics import ba, score
from docs.nist_p0 import compare
from docs.non_xas import xes

BASE = ba.base
MODES = ("neutral", "direct", "ion")
SUBS = ("4d3/2", "4d5/2")
OUT = ba.HERE / "ion.json"


def sources():
    return score.sources() | {"docs/nist_dynamics/ion.py": xes.digest(Path(__file__))}


def value(block, t, charge, v, h, s):
    """Independent scalar Sherman-Morrison, away from the inner poles."""
    k, r = block.kappa, block.radius
    p, q = BASE.dirac_coulomb.dirac_coulomb_outgoing(t, k, charge, r)
    f = C * q / p - k / (2 * r)
    gaps = block.energies - t
    if not np.min(abs(gaps)) > 1e-8:
        raise ArithmeticError("near pole, scalar check unsuitable")
    a = block.vectors.T @ v
    u = block.surface
    green = 1 / gaps
    y = f * ((u * green) @ a) ** 2 / (1 - f * ((u * green) @ u))
    # Variational correction of v^T G v. The outgoing resolvent is
    # complex symmetric, so the left iterate is transposed, not adjointed.
    wave = block.vectors @ (
        green * (a + u * (f * ((u * green) @ a) / (1 - f * ((u * green) @ u))))
    )
    correction = wave @ (v - (h - t * s) @ wave) + f * wave[len(v) // 2 - 2] ** 2
    green[block.energies < -1.5 * C_SQ] = 0
    y += (green * a) @ a
    if charge == 0:
        check = ba.ir.response(block, np.array([t]), a[:, None])[0]
        np.testing.assert_allclose(check, [y.real, 2 * y.imag], atol=1e-10, rtol=1e-10)
    result = y + correction
    return result.real * score.EV, 2 * result.imag * score.EV, 2 * y.imag * score.EV


def run(g):
    t0 = perf_counter()
    source = sources()
    ns, radius, step = BASE.GRIDS[g]
    r, spin = BASE.neutral("Ba", ns)
    ws = BASE.mesh(radius, step)
    x, _, _, _, errors = BASE.aug.representation(r, ws, vertices=False)
    if max(errors.values()) >= 1e-7:
        raise ArithmeticError("inaccurate projection")
    shells = {
        s.label: ba.CP.se._Shell(
            *np.split(x[s.n, s.kappa], 2), s.kappa, r.orbital_energies[s.label]
        )
        for s in r.subshells
    }
    vertex = ba.operators(shells, ba.CP.convol.ConvolCache(ws))
    cache = ba.CP.convol.ConvolCache(ws)
    raw = json.loads(score.gzip.decompress(score.ARCHIVE.read_bytes()))["Ba"][g]
    if raw["spinor_sha256"] != spin:
        raise ValueError("neutral mismatch")
    hs = BASE.neutral_df.fields(
        r.Z, r._nuclear_potential, list(shells.values()), [3, -4], cache, stream=True
    )
    rows = []
    for k, (h, s) in hs.items():
        if any(v.k == k for v in shells.values()):
            raise ValueError("occupied f")
        for sub in SUBS:
            pair = ["3p1/2", sub]
            inputs = []
            for target in raw["targets"]:
                if (
                    target["hole"] == "M1"
                    and k in target["kappas"]
                    and pair in target["pairs"]
                ):
                    j = target["j2"]
                    i = target["pairs"].index(pair)
                    v = vertex("M1", j, [pair], k)[:, 0]
                    for model in ("free", "diag"):
                        inputs.append((j, model, target[model][i], v))
            if not inputs:
                continue
            if min(b[2] for b in inputs) <= 0:
                raise ValueError("closed threshold")
            donors = [shells[a] for a in pair]
            p, q = [np.stack([getattr(a, c) for a in donors]) for c in ("p", "q")]
            pp, qq = BASE.shell_exchange.direct_field(p, q, np.ones(2), cache)
            f = h.copy()
            n = ws["ns"]
            for mode in MODES:
                if mode == "direct":
                    f[:n, :n] -= pp
                    f[n:, n:] -= qq
                elif mode == "ion":
                    for a in donors:
                        f += BASE.auger_exchange.exchange_block(
                            ws, cache, k, a.k, a.p, a.q
                        )
                        cache.release_shared_banks()
                charge = 0 if mode == "neutral" else 2
                occ = np.empty((2 * n, 0))
                b = BASE.op.projected_block(ws, f, s, k, occ)
                check = BASE.auger_exchange.matched_continuum(
                    ws, f, s, k, charge, np.array([v[2] for v in inputs]), occ
                )
                for i, (j, m, t, v) in enumerate(inputs):
                    y, w, unrefined = value(b, t, charge, v, f, s)
                    ww = 2 * np.pi * (check.coefficients[:, i] @ v) ** 2 * score.EV
                    err = max(
                        b.gram,
                        b.backward_error,
                        check.max_residual,
                        check.max_matching_error,
                    )
                    rows.append(
                        dict(
                            k=k,
                            sub=sub,
                            j2=j,
                            threshold=m,
                            mode=mode,
                            t_eV=t * score.EV,
                            pv=y,
                            width=w,
                            unrefined=unrefined,
                            matched=ww,
                            residual=err,
                        )
                    )
    if sources() != source:
        raise ValueError("source drift")
    return dict(
        grid=g,
        sources=source,
        spin=spin,
        rows=rows,
        wall_s=perf_counter() - t0,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def replay(cases):
    totals = {}
    allrows = {}
    for g in ("base", "fine"):
        d = cases[g]
        if (
            d["sources"] != sources()
            or d["grid"] != g
            or not (0 < d["peak_KiB"] < 3 * 1024**2 and d["wall_s"] > 0)
        ):
            raise ValueError("bad input")
        rows = allrows[g] = {}
        for r in d["rows"]:
            if not (
                r["width"] >= 0
                and 0 <= r["residual"] < 1e-7
                and abs(r["width"] - r["matched"]) < 1e-6
            ):
                raise ArithmeticError("charged-wave normalization mismatch")
            rows[r["mode"], r["threshold"], r["k"], r["j2"], r["sub"]] = r
        ref = {
            (m, t, k, j, b)
            for m in MODES
            for t in ["free", "diag"]
            for k in (3, -4)
            for b, v in zip(SUBS, (2, -3), strict=True)
            for j in ba.ir.allowed(-1, k, False)
            if j in ba.ir.allowed(1, v, False)
        }
        if set(rows) != ref or len(d["rows"]) != len(ref):
            raise ValueError("incomplete f channels")
        totals[g] = {
            m: {
                t: [
                    math.fsum(
                        r[a]
                        for r in rows.values()
                        if r["mode"] == m and r["threshold"] == t
                    )
                    for a in ["pv", "width"]
                ]
                for t in ("free", "diag")
            }
            for m in MODES
        }
    delta = max(
        abs(row[a] - allrows["base"][id][a])
        for id, row in allrows["fine"].items()
        for a in ("pv", "width")
    )
    return dict(max_mesh_eV=delta, sums_eV=totals)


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
            raise ValueError("changed results")
        print(d["report"])
