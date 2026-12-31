"""La IV 5p-hole / f-electron multiplet in jj, J1l and LS coupling."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

from atomx.angular.clebsch import clebsch_gordan as cg
from atomx.angular.wigner import wigner_9j
from atomx.constants import HARTREE_CM1, HARTREE_EV
from atomx.methods import mbpt, rpa
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.numerics.bspline.convol import ConvolCache
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.properties.transitions.multipole import radial_eL
from docs.non_xas import rixs

SOURCE = "https://physics.nist.gov/cgi-bin/ASD/energy1.pl?biblio=1&conf_out=1&j_out=1&lande_out=1&level_out=1&perc_out=1&spectrum=La+IV&term_out=1&format=3&units=0&output=0"
TSV_SHA = "b331e51527f12b9f8e9f519575503fa1a3dc8a3f453e8c465aec04de752fb50a"
P_HOLES = ((5, 1), (5, -2))
MODELS = ("5p_TDA", "n45_TDA", "n45_TDHF")


def jk_labels(j):
    """Doubled J_core and K, integer J. Include absent terms."""
    return [
        (h, k, j) for h in (1, 3) for k in range(6 - h, 7 + h, 2) if abs(k - 2 * j) == 1
    ]


def label(key):
    h, k, j = key
    return f"p{h}/2[{k}/2]J{j}"


def read_asd(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TSV_SHA:
        raise ValueError("changed La IV NIST attachment")
    table = {}
    with path.open(encoding="utf8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        ground = next(reader)
        if (
            ground["Configuration"],
            ground["Term"],
            ground["J"],
            ground["Level (cm-1)"],
        ) != ("5p6", "1S", "0", "0.0"):
            raise ValueError("unexpected energy reference")
        for row in reader:
            if not row["Configuration"].endswith(".4f"):
                continue
            parent = re.fullmatch(r"5p5\.\(2P\*<([13])/2>\)\.4f", row["Configuration"])
            term = re.fullmatch(r"2\[(\d)/2\]", row["Term"])
            if not parent or not term or row["Prefix"] or row["Suffix"]:
                raise ValueError("unknown term or energy status")
            j = int(row["J"])
            key = (int(parent[1]), int(term[1]), j)
            if key not in jk_labels(j) or key in table:
                raise ValueError("invalid J1l term")
            level = row["Level (cm-1)"]
            table[key] = float(level) if level else None
    if len(table) != 8 or sum(v is not None for v in table.values()) != 6:
        raise ValueError("incomplete ASD levels")
    return table


def setup(ns, cap):
    occupied = [[-1], [-1, 1, -2], [-1, 1, -2, 2, -3], [-1, 1, -2, 2, -3], [-1, 1, -2]]
    shells = [
        Subshell(n, k, 2 * abs(k)) for n, ks in enumerate(occupied, 1) for k in ks
    ]
    df = DFSolver(
        Z=57,
        subshells=shells,
        ns=ns,
        ks=9,
        r_max=50,
        nuclear="point",
        starting_potential="tfda",
    )
    result = df.solve(tol=1e-8, max_iter=100)
    if not result.converged or not result.residual <= 1e-8:
        raise ValueError("unconverged La3+ field")
    orb = {key: (p, q) for key, (p, q, _) in result.orbitals_by_subshell().items()}
    eps = {(s.n, s.kappa): result.orbital_energies[s.label] for s in shells}
    holes = [key for key in eps if key[0] >= 4]
    # Stream each shell/rank once for all angular channels, with the same
    # V^N projection as dense_continuum_virtuals. n=100 denotes a radial index.
    fields = mbpt._build_closed_shell_focks(
        result,
        [k for k in range(-8, 9) if k],
        cache=ConvolCache(df.bsp_data),
        potential_mode="VN",
    )
    v, e = {}, {}
    for k, (field, metric) in fields.items():
        _, states = mbpt._virtual_basis_from_fock(result, k, field, metric, cap, True)
        for i, (p, q, energy) in enumerate(states, 100):
            v[i, k] = (p, q)
            e[i, k] = energy
    orb.update(v)
    eps.update(e)
    rpa._check_ph_metric(orb, df.bsp_data, 0, holes, list(v))
    return (
        orb,
        df.bsp_data,
        eps,
        holes,
        e,
        dict(energy_Ha=result.total_energy, residual=result.residual),
    )


def kernels(orb, data, eps, holes, e, j):
    pairs = rpa.ph_pairs_for(holes, list(e), 2 * j, 1)
    a, b = rpa._ph_kernels(pairs, orb, ConvolCache(data), 2 * j)
    a[np.diag_indices(len(pairs))] += [eps[p] - eps[h] for p, h in pairs]
    for matrix in (a, b):
        np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-10)
    return pairs, a, b


def tdhf(a, b):
    """Stable TDHF, A−B=L Lᵀ, Lᵀ(A+B)L v=ω²v. Return metric-normalized X,Y."""
    lower = np.linalg.cholesky(a - b)
    w2, v = np.linalg.eigh(lower.T @ (a + b) @ lower)
    if not np.all(w2 > 0):
        raise ValueError("unstable TDHF")
    w = np.sqrt(w2)
    plus = (lower @ v) / np.sqrt(w)
    minus = solve_triangular(lower.T, v, lower=False) * np.sqrt(w)
    return w, (plus + minus) / 2, (plus - minus) / 2


def jk_coefficient(jp, jh, k, j, m=0):
    """<((jh l)K s)JM | ((l s)jp jh)JM>. Grant phase applied separately."""
    value = 0.0
    for ml in range(-6, 7, 2):
        for ms in (-1, 1):
            mp = ml + ms
            mh = 2 * m - mp
            mk = mh + ml
            if abs(mp) > jp or abs(mh) > jh or abs(mk) > k:
                continue
            value += (
                cg(6, ml, 1, ms, jp, mp)
                * cg(jp, mp, jh, mh, 2 * j, 2 * m)
                * cg(jh, mh, 6, ml, k, mk)
                * cg(k, mk, 1, ms, 2 * j, 2 * m)
            )
    return value


@lru_cache(maxsize=5)
def angular(j):
    """Transform all allowed 5p^-1 f channels at fixed J, never a truncated subset."""
    jj = [(p, h) for p in (5, 7) for h in (1, 3) if abs(p - h) <= 2 * j <= p + h]
    jk = jk_labels(j)
    ls = [(l, s) for l in (2, 3, 4) for s in (0, 1) if abs(l - s) <= j <= l + s]
    phase = np.array([(-1) ** ((p + h) // 2 + 1) for p, h in jj])
    u = (
        np.array(
            [
                [jk_coefficient(p, h, k, j) if h == parent else 0.0 for p, h in jj]
                for parent, k, _ in jk
            ]
        )
        * phase
    )
    v = (
        np.array(
            [
                [
                    np.sqrt((p + 1) * (h + 1) * (2 * l + 1) * (2 * s + 1))
                    * wigner_9j(6, 1, p, 2, 1, h, 2 * l, 2 * s, 2 * j)
                    for p, h in jj
                ]
                for l, s in ls
            ]
        )
        * phase
    )
    for t in (u, v):
        np.testing.assert_allclose(t.T @ t, np.eye(len(jj)), atol=1e-10, rtol=0)
    return jj, jk, ls, u, v


def projections(j, state, orb, metric):
    """Trace both radial coordinates after coherent summation within each channel."""
    jj, jk, ls, u, v = angular(j)
    particles = np.zeros((len(jj), len(metric)))
    holes = np.stack([orb[5, 1 if h == 1 else -2][0] for _, h in jj])
    norm = 0.0
    for (p, h), a in state.items():
        if h in P_HOLES and p[1] in (3, -4):
            index = jj.index((2 * abs(p[1]) - 1, 2 * abs(h[1]) - 1))
            particles[index] += a * orb[p][0]
            norm += a * a
    gram = (particles @ metric @ particles.T) * (holes @ metric @ holes.T)
    trace = np.trace(gram)
    if not 0 < trace <= norm + 1e-10:
        raise ArithmeticError("invalid large-component norm")
    wk = np.diag(u @ gram @ u.T)
    wl = np.diag(v @ gram @ v.T)
    np.testing.assert_allclose([wk.sum(), wl.sum()], trace, atol=1e-10, rtol=0)
    return dict(
        p_hole_f_weight=norm,
        large_weight=trace,
        jj={f"p{h}/2_f{p}/2": a for (p, h), a in zip(jj, np.diag(gram), strict=True)},
        LS={f"{2 * s + 1}{'SPDFG'[l]}": a for (l, s), a in zip(ls, wl, strict=True)},
        triplet_fraction=sum(a for (_, s), a in zip(ls, wl, strict=True) if s == 1)
        / trace,
        J1l={label(k): a for k, a in zip(jk, wk, strict=True)},
    )


def solve(j, pairs, a, b, orb, metric, backward):
    if backward:
        w, x, y = tdhf(a, b)
    else:
        w, x = np.linalg.eigh(a)
        y = np.zeros_like(x)
    selectors = [
        i
        for i, (p, h) in enumerate(pairs)
        if h in P_HOLES and p in [(100, 3), (100, -4)]
    ]
    jk = jk_labels(j)
    if len(selectors) != len(jk) or w[0] <= 0:
        raise ValueError("missing f channels or nonpositive excitation")
    strength = (x[selectors] ** 2).sum(axis=0) / (x * x).sum(axis=0)
    take = np.argsort(-strength)[: len(jk)]
    w, x, y = w[take], x[:, take], y[:, take]
    residual = abs(a @ x + b @ y - x * w).max(axis=0)
    if backward:
        residual = np.maximum(residual, abs(b @ x + a @ y + y * w).max(axis=0))
    if not max(residual) <= 1e-9:
        raise ArithmeticError(f"ph residual {max(residual)}")
    np.testing.assert_allclose(x.T @ x - y.T @ y, np.eye(len(jk)), atol=1e-9, rtol=0)
    states = [dict(zip(pairs, c / np.linalg.norm(c), strict=True)) for c in x.T]
    rows = [projections(j, s, orb, metric) for s in states]
    scores = np.array([[row["J1l"][label(k)] for k in jk] for row in rows])
    indices, columns = linear_sum_assignment(-scores)
    output = {}
    for i, col in zip(indices, columns, strict=True):
        match = scores[i, col]
        output[jk[col]] = dict(
            rows[i],
            energy_eV=w[i] * HARTREE_EV,
            residual_Ha=residual[i],
            lowest_f_weight=strength[take[i]],
            Y_norm2=y[:, i] @ y[:, i],
            assigned_weight=match,
            clear=bool(strength[take[i]] > 0.5 and match > 0.5),
        )
    if j <= 2 and not backward:
        idx = int(np.argmax([row["LS"]["3D"] for row in rows]))
        if rows[idx]["LS"]["3D"] <= 0.5:
            raise ValueError("ambiguous RIXS triplet D final state")
        return output, (states[idx], w[idx] * HARTREE_EV)
    return output, None


def decay(pole, states, orb, data):
    """One 4d^-1 pole, two disjoint final states. Sum all radiating p-hole paths."""
    radial = {
        (h, c): radial_eL(*orb[h], *orb[c], data, L=1)
        for h in [(4, 1), (4, -2), *P_HOLES]
        for c in [(4, 2), (4, -3)]
    }
    rates = []
    energies = []
    branches = []
    for j, (final, loss) in enumerate(states, 1):
        full = rixs.emission(pole, final, radial, j)
        # Opposite parities eliminate s and d holes for a common p or f spectator.
        partial = [
            rixs.emission(
                pole,
                {(p, h): amp for (p, h), amp in final.items() if h[0] == n},
                radial,
                j,
            )
            for n in (4, 5)
        ]
        np.testing.assert_allclose(
            full / full.sum(),
            [0.5, 0.0, 0.5] if j == 1 else [0.3, 0.4, 0.3],
            atol=1e-12,
            rtol=0,
        )
        rates.append(full.sum() * (rixs.INCIDENT - loss) ** 3)
        energies.append(loss)
        branches.append(
            dict(
                q_strengths_au=full.tolist(),
                interference_fraction=1 - np.sum(partial) / full.sum(),
            )
        )
    return dict(
        d1_eV=energies[0],
        splitting_eV=energies[1] - energies[0],
        ratio=rates[0] / rates[1],
        branches=branches,
    )


def calculate(ns, caps):
    orb, data, eps, holes, e, df = setup(ns, max(caps))
    _, s = build_dirac_matrices(ns, 3, 0, data)
    runs = {cap: {name: dict(levels={}, dims=[]) for name in MODELS} for cap in caps}
    triplets = {cap: {name: [] for name in MODELS[:2]} for cap in caps}
    for j in range(1, 6):
        pairs, a, b = kernels(orb, data, eps, holes, e, j)
        for cap in caps:
            for model in MODELS:
                indices = [
                    i
                    for i, (p, h) in enumerate(pairs)
                    if e[p] <= cap and (model != MODELS[0] or h in P_HOLES)
                ]
                sub = np.ix_(indices, indices)
                levels, triplet = solve(
                    j,
                    [pairs[i] for i in indices],
                    a[sub],
                    b[sub],
                    orb,
                    s[:ns, :ns],
                    model == MODELS[2],
                )
                runs[cap][model]["levels"].update(levels)
                runs[cap][model]["dims"].append(len(indices))
                if triplet is not None:
                    triplets[cap][model].append(triplet)
    for cap in caps:
        pole, pole_info, _ = rixs.root(
            orb,
            data,
            eps,
            [p for p in e if e[p] <= cap and p[1] in (1, -2, 3, -4)],
            2,
            1,
        )
        for name, states in triplets[cap].items():
            runs[cap][name]["decay"] = decay(pole, states, orb, data)
        runs[cap].update(initial=df, pole=pole_info)
    return runs


def score(levels, table):
    expected = {k for j in range(1, 6) for k in jk_labels(j)}
    known = {
        key: value * HARTREE_EV / HARTREE_CM1
        for key, value in table.items()
        if value is not None
    }
    if set(levels) != expected or len(known) != 6 or not set(table) <= expected:
        raise ValueError("incomplete La IV comparison")
    errors = {key: levels[key]["energy_eV"] - energy for key, energy in known.items()}
    intervals = {}
    for k in (3, 5):
        lo, hi = (3, k, k // 2), (3, k, k // 2 + 1)
        intervals[f"p3/2[{k}/2]"] = dict(
            experiment_eV=known[hi] - known[lo],
            theory_eV=levels[hi]["energy_eV"] - levels[lo]["energy_eV"],
            error_eV=errors[hi] - errors[lo],
        )
    absolute = np.abs(list(errors.values()))
    return dict(
        errors_eV={label(k): value for k, value in errors.items()},
        intervals=intervals,
        all_six_clear=all(levels[k]["clear"] for k in known),
        mae_eV=np.mean(absolute),
        max_abs_eV=np.max(absolute),
        interval_mae_eV=np.mean([abs(t["error_eV"]) for t in intervals.values()]),
    )


def compare_films(main):
    models = {k: main[k]["decay"] for k in MODELS[:2]}
    models["LaAlO3_transfer"] = rixs.LIU
    scans = {}
    for tag, (meta, x, y) in rixs.films(rixs.records()).items():
        _, d1, sigma = rixs.FILMS[tag]
        scores = {key: rixs.compare(m, x, y, d1, sigma) for key, m in models.items()}
        scans[tag] = dict(
            id=meta["id"],
            sha256=meta["sha256"],
            data_sha256=meta["data_sha256"],
            table_d1_eV=d1,
            table_uncertainty_eV=sigma,
            scores=scores,
        )
    return dict(scans=scans, summary={k: rixs.summarize(scans, k) for k in models})


def convergence(name, main, tests):
    base = main[name]
    line = max(
        abs(v["energy_eV"] - other[name]["levels"][k]["energy_eV"])
        for other in tests
        for k, v in base["levels"].items()
    )
    interval = max(
        abs(v["theory_eV"] - other[name]["score"]["intervals"][k]["theory_eV"])
        for other in tests
        for k, v in base["score"]["intervals"].items()
    )
    ratio = None
    if "decay" in base:
        ratio = max(
            abs(other[name]["decay"]["ratio"] / base["decay"]["ratio"] - 1)
            for other in tests
        )
    return dict(
        max_level_change_eV=line,
        max_interval_change_eV=interval,
        max_relative_ratio_change=ratio,
        passed=bool(max(line, interval) <= 0.01 and (ratio is None or ratio <= 0.01)),
    )


def report(path):
    table = read_asd(path)
    coarse = calculate(80, (100,))[100]
    hi = calculate(100, (100, 200))
    main = hi[100]
    tests = [coarse, hi[200]]
    for run in (main, *tests):
        for model in MODELS:
            run[model]["score"] = score(run[model]["levels"], table)
    checks = {name: convergence(name, main, tests) for name in MODELS}
    base = main[MODELS[0]]["score"]
    for name in MODELS[1:]:
        now = main[name]["score"]
        now["improved_all"] = bool(
            now["all_six_clear"]
            and base["all_six_clear"]
            and checks[name]["passed"]
            and checks[MODELS[0]]["passed"]
            and all(
                now[k] < base[k] for k in ("mae_eV", "max_abs_eV", "interval_mae_eV")
            )
        )
    controls = {}
    for tag, run in zip(("ns80_100Ha", "ns100_200Ha"), tests, strict=True):
        controls[tag] = {
            name: dict(
                energy_eV={
                    label(k): v["energy_eV"] for k, v in run[name]["levels"].items()
                },
                ratio=run[name]["decay"]["ratio"] if name in MODELS[:2] else None,
                max_residual_Ha=max(
                    v["residual_Ha"] for v in run[name]["levels"].values()
                ),
            )
            for name in MODELS
        }
    for name in MODELS:
        main[name]["levels"] = {
            label(k): v for k, v in sorted(main[name]["levels"].items())
        }
    return dict(
        baseline="f2531681",
        source_sha256={
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, rixs.__file__, rpa.__file__, mbpt.__file__)
        },
        NIST_url=SOURCE,
        NIST_sha256=TSV_SHA,
        NIST_cm1={label(k): v for k, v in table.items()},
        HARTREE_EV=HARTREE_EV,
        HARTREE_CM1=HARTREE_CM1,
        ns100_100Ha=main,
        controls=controls,
        convergence=checks,
        films=compare_films(main),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = report(args.tsv)
    args.output.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(data["convergence"], data["films"]["summary"])
