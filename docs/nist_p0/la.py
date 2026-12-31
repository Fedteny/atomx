"""La IV. Union of a closed-shell TDA space and a 5p,4f complete active space."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import cache
from itertools import product
from math import comb, prod
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, eye

from atomx.angular.csf_hamiltonian import _bits, _ops_sign, two_body_angular
from atomx.angular.mscheme import _jplus_apply
from atomx.constants import HARTREE_EV
from atomx.methods import ci, rpa
from atomx.numerics.bspline.convol import ConvolCache
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.physics.csf import matrix, sparse_ci
from docs.nist_spin import la as base
from docs.non_xas import rixs

P = base.P_HOLES
F = ((100, 3), (100, -4))
OCC = (*P, (5, -1))
VIR = (*F, (100, -1), (100, 2), (100, -3))
REFERENCE = (1 << 8) - 1
MODELS = ("TDA", "SD", "SDT", "CAS", "VSD", "VSDT")
HISTORY = Path(base.__file__).with_suffix(".json")


def check(x, what):
    error = float(np.max(abs(x), initial=0.0))
    if not error <= 1e-9:
        raise ArithmeticError(f"{what}: {error}")
    return error


@cache
def active_layout():
    """Order the active spinors by (n,κ,m). Retain every M=0 determinant."""
    keys = sorted(OCC + VIR)
    sizes = [2 * abs(k) for _, k in keys]
    patterns = []
    original_patterns = set()
    dimension_all = 0
    limits = [range(n + 1) for n in sizes]
    for occ in product(*limits):
        if sum(occ) != 8:
            continue
        counts = dict(zip(keys, occ, strict=True))
        if sum(counts[k] for k in P + F) % 2:
            continue
        active = sum(counts[k] for k in P + F) == 6 and counts[5, -1] == 2
        if sum(counts[k] for k in VIR) > 3 and not active:
            continue
        patterns.append(tuple((*key, n) for key, n in counts.items()))
        dimension_all += prod(comb(size, n) for size, n in zip(sizes, occ, strict=True))
        if active:
            original_patterns.add(occ)
    masks, spins = sparse_ci.enumerate_determinants(patterns, keys)
    if masks[0] != REFERENCE or any(s[:2] not in OCC for s in spins[:8]):
        raise ValueError("unexpected active ordering")
    ranks = np.array([(d >> 8).bit_count() for d in masks])
    # J² = J−J+ on the M=0 sector. Each subshell occupation is conserved.
    groups = defaultdict(list)
    ranges = []
    for start, size in zip(np.cumsum([0] + sizes[:-1]).tolist(), sizes, strict=True):
        ranges.append((start, (1 << size) - 1))
    rows, cols, weights, outputs = [], [], [], {}
    for i, d in enumerate(masks):
        occupation = []
        for start, full in ranges:
            part = (d >> start) & full
            occupation.append(part.bit_count())
            for dst, value in _jplus_apply(full.bit_count() - 1, part).items():
                raised = d ^ ((part ^ dst) << start)
                rows.append(outputs.setdefault(raised, len(outputs)))
                cols.append(i)
                weights.append(value)
        groups[tuple(occupation)].append(i)
    raise_m = csr_matrix((weights, (rows, cols)), shape=(len(outputs), len(masks)))
    j2 = (raise_m.T @ raise_m).tocsr()
    blocks = defaultdict(list)
    total = compact = 0
    for counts, idx in groups.items():
        w, u = np.linalg.eigh(j2[idx][:, idx].toarray())
        js = np.rint(np.sqrt(w + 0.25) - 0.5).astype(int)
        check(w - js * (js + 1), "J² roots")
        dimension = int(sum(2 * js + 1))
        total += dimension
        original = counts in original_patterns
        if original:
            compact += dimension
        for j in np.unique(js):
            if ranks[idx[0]] != 1:
                blocks[int(j)].append((idx, u[:, js == j], original))
    if compact != comb(20, 6) or total != dimension_all:
        raise ArithmeticError("missing J sectors")
    projectors = {}
    for j, by_pattern in blocks.items():
        rows, cols, weights, rank = [], [], [], []
        for idx, u, original in by_pattern:
            n = u.shape[1]
            rows.extend(np.repeat(idx, n))
            cols.extend(np.tile(np.arange(n) + len(rank), len(idx)))
            weights.extend(u.ravel())
            rank.extend([ranks[idx[0]] if original else -ranks[idx[0]]] * n)
        c = csr_matrix((weights, (rows, cols)), shape=(len(masks), len(rank)))
        check((j2 @ c - j * (j + 1) * c).data, "J² projection")
        check((c.T @ c - eye(len(rank))).data, "orthogonal projection")
        projectors[j] = (c, np.asarray(rank))
    return masks, spins, ranks, j2, projectors


def integrals(orb, data):
    """Vectorize <ab||cd> in radial c for the single-to-double coupling."""
    convolution = ConvolCache(data)
    labels = {key: i for i, key in enumerate(orb)}
    large, small = np.stack(list(orb.values()), axis=1)

    @cache
    def radial(a, b, d, k):
        p, q = rpa._hole_potential(orb[b], orb[d], convolution, k)
        return large @ (p @ orb[a][0]) + small @ (q @ orb[a][1])

    @cache
    def antisymmetric(a, b, c, d):
        # c carries only (κ,2m). Interchange the bra spinors for exchange.
        v = np.zeros(len(labels))
        for x, y, sign in ((a, b, 1.0), (b, a, -1.0)):
            for k, w in two_body_angular(*x[1:], *y[1:], *c, *d[1:]):
                v += sign * w * radial(x[:2], y[:2], d[:2], k)
        return v

    return labels, antisymmetric


def active_hamiltonian(orb, data, eps, indices, g):
    """Subtract the active occupied contraction from F to restore frozen-core h."""
    masks, spins, _, j2, _ = active_layout()
    matrix._reset_memo()
    corrections = {}
    for key in OCC + VIR:
        n, k = key
        x = (n, k, 1)
        for right in OCC + VIR:
            if right[1] != k:
                continue
            active_field = sum(g(x, h, (k, 1), h)[indices[right]] for h in spins[:8])
            args = (*orb[key], *orb[right], k, 57, data, data["ns"])
            bare = matrix._h_one_body(*args) / matrix._norm_sq(
                *orb[right], k, 57, data, data["ns"]
            )
            corrections[key, right] = (
                (eps[key] if key == right else 0) - active_field - bare
            )
    h = sparse_ci.assemble_sparse_hamiltonian(
        masks, spins, orb, data, 57, data["ns"], one_body_delta=corrections
    )
    h = h - eye(len(masks)) * h[0, 0]
    check((h - h.T).data, "active Hermiticity")
    error = check((j2 @ h - h @ j2).data, "[J²,H]")
    return h, error


def mixed_block(j, pairs, indices, g):
    """<ab;ij|H|c;k> in the signed determinant basis, and active ph columns."""
    masks, spins, ranks, _, _ = active_layout()
    groups = defaultdict(list)
    for col, (p, h) in enumerate(pairs):
        groups[p[1], h].append(col)
    where = {d: i for i, d in enumerate(masks)}
    active = {}
    doubles = np.flatnonzero(ranks == 2)
    mixed = np.zeros((len(doubles), len(pairs)))
    signed = []
    for r in doubles:
        mask = masks[r]
        i, t = _bits(REFERENCE & ~mask)
        a, b = _bits(mask & ~REFERENCE)
        phase = _ops_sign(REFERENCE, [(a, True), (b, True), (t, False), (i, False)])
        signed.append((phase, spins[i], spins[t], spins[a], spins[b]))
    for (kp, h), cols in groups.items():
        pidx = [indices[pairs[col][0]] for col in cols]
        coeff = dict(rpa._ph_tensor(kp, h[1], 2 * j))
        for col in cols:
            p, _ = pairs[col]
            if p in VIR and h in OCC:
                vec = np.zeros(len(masks))
                for m, w in coeff.items():
                    a = spins.index((*p, m))
                    i = spins.index((*h, m))
                    vec[where[REFERENCE ^ (1 << i) ^ (1 << a)]] = w * _ops_sign(
                        REFERENCE, [(a, True), (i, False)]
                    )
                active[col] = vec
        if h not in OCC and (100, kp) not in VIR:
            continue
        for row, (phase, i, t, a, b) in enumerate(signed):
            # δ_ik <ab||ct> - δ_tk <ab||ci>
            for y, z, s in ((i, t, 1), (t, i, -1)):
                m = y[-1]
                if h == y[:2] and m in coeff:
                    mixed[row, cols] += phase * s * coeff[m] * g(a, b, (kp, m), z)[pidx]
            # −δ_ac <kb||it> + δ_bc <ka||it> (real Coulomb integrals)
            for y, z, s in ((a, b, -1), (b, a, 1)):
                m = y[-1]
                if kp == y[1] and m in coeff:
                    col = cols[0]
                    if pairs[col][0] != y[:2]:
                        raise ValueError("active particles must be lowest radial roots")
                    mixed[row, col] += (
                        phase * s * coeff[m] * g(i, t, (h[1], m), z)[indices[h]]
                    )
    return doubles, mixed, active


def union(j, pairs, a, ham, indices, g):
    _, _, _, j2, projs = active_layout()
    c, q = projs[j]
    doubles, mixed, active = mixed_block(j, pairs, indices, g)
    checks = {
        "mixed_j": check(
            j2[doubles][:, doubles] @ mixed - j * (j + 1) * mixed, "J²H_SD"
        )
    }
    cross = np.zeros((len(q), len(pairs)))
    cross[abs(q) == 2] = c[doubles][:, abs(q) == 2].T @ mixed
    if active:
        cols = list(active)
        s = np.column_stack(list(active.values()))
        check(s.T @ s - np.eye(len(cols)), "ph orthonormality")
        hs = ham @ s
        checks["tda"] = check(s.T @ hs - a[np.ix_(cols, cols)], "TDA bridge")
        checks["doubles"] = check(hs[doubles] - mixed[:, cols], "SD signs")
        # Only active singles can couple to triples. Higher ranks vanish.
        cross[:, cols] = c.T @ hs
    if len(q) + len(a) > 3200:
        raise MemoryError("CI block exceeds declared size")
    full = np.block([[a, cross.T], [cross, (c.T @ ham @ c).toarray()]])
    check(full - full.T, "combined Hermiticity")
    return full, np.r_[np.ones(len(a), dtype=int), q], checks


def included(name, q):
    """q is the rank, negated for additional valence configurations."""
    if name not in MODELS:
        raise ValueError("unknown space")
    if name in ("TDA", "SD", "SDT"):
        return (q >= 0) & (q <= dict(TDA=1, SD=2, SDT=3)[name])
    return q >= dict(CAS=0, VSD=-2, VSDT=-3)[name]


def low_roots(h, selectors, solver="davidson"):
    """Use a spectral-projector trace certificate, never an energy assignment."""
    n = len(selectors)
    if not n or len(set(selectors)) != n:
        raise ValueError("empty or duplicate selected subspace")
    if solver == "davidson":
        w, x, _ = ci.davidson_eigh(h, n, tol=1.0e-11)
    elif solver == "dense":
        w, x = eigh(h, subset_by_index=[0, n - 1])
    else:
        raise ValueError("unknown CI solver")

    def strength(x):
        return np.sum(x[selectors] ** 2, axis=0)

    rest = n - strength(x).sum()
    if rest >= 0.5 or min(strength(x)) <= 0.5:
        w, x = eigh(h)
        keep = np.argsort(-strength(x))[:n]
        w, x = w[keep], x[:, keep]
    check(h @ x - x * w, "CI residual")
    check(x.T @ x - np.eye(n), "CI normalization")
    return w, x


def populations(q, x):
    return np.bincount(abs(q), weights=x * x, minlength=7).tolist()


def solve(j, pairs, h, q, orb, metric, run, solver):
    if j == 0:
        ref = np.flatnonzero(q == 0)
        if len(ref) != 1:
            raise ValueError("missing ground configuration")
        w, x = eigh(h, subset_by_index=[0, 0])
        weight = x[ref[0], 0] ** 2
        if not weight > 0.5:
            raise ValueError("ambiguous ground state")
        run["ground"] = dict(
            shift_eV=w[0] * HARTREE_EV,
            reference_weight=weight,
            rank_weights=populations(q, x[:, 0]),
            residual_Ha=check(h @ x - x * w, "ground residual"),
        )
        return None
    selectors = [i for i, (p, hole) in enumerate(pairs) if p in F and hole in P]
    jk = base.jk_labels(j)
    if len(selectors) != len(jk):
        raise ValueError("incomplete 5p to 4f space")
    w, x = low_roots(h, selectors, solver)
    residual = np.max(abs(h @ x - x * w), axis=0)
    losses = w * HARTREE_EV - run["ground"]["shift_eV"]
    if not min(losses) > 0:
        raise ValueError("nonpositive excitation")
    states = [dict(zip(pairs, c[: len(pairs)], strict=True)) for c in x.T]
    rows = [base.projections(j, state, orb, metric) for state in states]
    scores = np.array([[row["J1l"][base.label(k)] for k in jk] for row in rows])
    idx, cols = linear_sum_assignment(-scores)
    for i, col in zip(idx, cols, strict=True):
        lowest = np.sum(x[selectors, i] ** 2)
        run["levels"][jk[col]] = dict(
            rows[i],
            energy_eV=losses[i],
            relative_to_DF_eV=w[i] * HARTREE_EV,
            rank_weights=populations(q, x[:, i]),
            residual_Ha=residual[i],
            lowest_f_weight=lowest,
            assigned_weight=scores[i, col],
            clear=bool(lowest > 0.5 and scores[i, col] > 0.5),
        )
    if j in (1, 2):
        i = int(np.argmax([row["LS"]["3D"] for row in rows]))
        if not rows[i]["LS"]["3D"] > 0.5:
            raise ValueError("ambiguous 3D line")
        return states[i], losses[i]
    return None


def calculate(ns, caps, solver):
    orb, data, eps, holes, e, df = base.setup(ns, max(caps))
    _, metric = build_dirac_matrices(ns, 3, 0, data)
    indices, g = integrals(orb, data)
    ham, error = active_hamiltonian(orb, data, eps, indices, g)
    runs = {cap: {name: dict(levels={}, dims=[]) for name in MODELS} for cap in caps}
    triplets = {(cap, name): [] for cap in caps for name in MODELS}
    checks = []
    for j in range(6):
        pairs, a, _ = base.kernels(orb, data, eps, holes, e, j)
        full, q, bridge = union(j, pairs, a, ham, indices, g)
        checks.append(bridge)
        for cap in caps:
            take = np.ones(len(q), dtype=bool)
            take[: len(pairs)] = [e[p] <= cap for p, _ in pairs]
            sub = [pair for i, pair in enumerate(pairs) if take[i]]
            for name in MODELS:
                use = take & included(name, q)
                run = runs[cap][name]
                run["dims"].append(int(sum(use)))
                triplet = solve(
                    j,
                    sub,
                    full[np.ix_(use, use)],
                    q[use],
                    orb,
                    metric[:ns, :ns],
                    run,
                    solver,
                )
                if triplet is not None:
                    triplets[cap, name].append(triplet)
    for cap in caps:
        pole, info, _ = rixs.root(
            orb,
            data,
            eps,
            [p for p in e if e[p] <= cap and p[1] in (1, -2, 3, -4)],
            2,
            1,
        )
        for name in MODELS:
            run = runs[cap][name]
            run["decay"] = base.decay(pole, triplets[cap, name], orb, data)
            run["pole_from_ground_eV"] = (
                info["excitation_eV"] - run["ground"]["shift_eV"]
            )
        runs[cap].update(
            initial=df,
            pole_vs_DF=info,
            bridge=checks,
            commutator_Ha=error,
            active_m0=len(active_layout()[0]),
            active_nnz=ham.nnz,
        )
    return runs


def compare_films(main):
    models = {name: main[name]["decay"] for name in MODELS}
    models["LaAlO3_transfer"] = rixs.LIU
    scans = {}
    for tag, (meta, x, y) in rixs.films(rixs.records()).items():
        if len(x) != 214:
            raise ValueError("changed loss window")
        _, d1, sigma = rixs.FILMS[tag]
        scans[tag] = dict(
            id=meta["id"],
            sha256=meta["sha256"],
            data_sha256=meta["data_sha256"],
            table_d1_eV=d1,
            table_uncertainty_eV=sigma,
            scores={key: rixs.compare(m, x, y, d1, sigma) for key, m in models.items()},
        )
    return dict(scans=scans, summary={k: rixs.summarize(scans, k) for k in models})


def compact(run):
    return {
        name: dict(
            ground_shift_eV=run[name]["ground"]["shift_eV"],
            levels_eV={
                base.label(k): v["energy_eV"] for k, v in run[name]["levels"].items()
            },
            max_residual_Ha=max(
                run[name]["ground"]["residual_Ha"],
                *(v["residual_Ha"] for v in run[name]["levels"].values()),
            ),
            decay=run[name]["decay"],
            dims=run[name]["dims"],
        )
        for name in MODELS
    }


def compare_reference(main):
    old = json.loads(HISTORY.read_text())["ns100_100Ha"]
    prior = old["n45_TDA"]
    change = max(
        abs(v["energy_eV"] - prior["levels"][base.label(k)]["energy_eV"])
        for k, v in main["TDA"]["levels"].items()
    )
    if (
        change > 1e-7
        or abs(main["TDA"]["decay"]["ratio"] - prior["decay"]["ratio"]) > 1e-7
    ):
        raise ArithmeticError("TDA replay changed")
    return dict(
        max_TDA_change_eV=change,
        scores={name: old[name]["score"] for name in base.MODELS},
    )


def improved(main, checks, name):
    candidate = main[name]
    return bool(
        all(
            checks[k]["passed"] and all(v["clear"] for v in main[k]["levels"].values())
            for k in ("TDA", name)
        )
        and all(
            candidate["score"][m] < main["TDA"]["score"][m]
            for m in ("mae_eV", "max_abs_eV", "interval_mae_eV")
        )
    )


def report(path, solver="davidson"):
    table = base.read_asd(path)
    coarse = calculate(80, (100,), solver)[100]
    fine = calculate(100, (100, 200), solver)
    main = fine[100]
    history = compare_reference(main)
    controls = {"ns80_100Ha": coarse, "ns100_200Ha": fine[200]}
    for run in (main, *controls.values()):
        for name in MODELS:
            run[name]["score"] = base.score(run[name]["levels"], table)
    checks = {
        name: base.convergence(name, main, list(controls.values())) for name in MODELS
    }
    for name in MODELS[1:]:
        main[name]["score"]["improved_over_n45_TDA"] = improved(main, checks, name)
    for name in MODELS:
        main[name]["levels"] = {
            base.label(k): v for k, v in sorted(main[name]["levels"].items())
        }
    source = Path(__file__).resolve().parents[2]
    paths = [
        Path(m.__file__).resolve()
        for m in (base, rixs, rpa, sparse_ci, matrix, base.mbpt, ci)
    ]
    paths.extend((Path(__file__).resolve(), HISTORY.resolve()))
    return dict(
        baseline="f4cf5384",
        solver=solver,
        source_sha256={
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
        NIST_url=base.SOURCE,
        NIST_sha256=base.TSV_SHA,
        NIST_cm1={base.label(k): v for k, v in table.items()},
        previous=history,
        ns100_100Ha=main,
        controls={tag: compact(run) for tag, run in controls.items()},
        convergence=checks,
        films=compare_films(main),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", choices=("davidson", "dense"), default="davidson")
    args = parser.parse_args()
    data = report(args.tsv, args.solver)
    args.output.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    for name in MODELS:
        print(
            name,
            data["ns100_100Ha"][name]["score"],
            data["films"]["summary"][name],
            data["convergence"][name],
        )
