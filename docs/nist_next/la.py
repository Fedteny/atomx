"""La IV valence CI with a linked Hermitian external-pair correction."""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import numpy as np

from atomx.angular.csf_hamiltonian import two_body_angular
from atomx.constants import HARTREE_EV
from atomx.methods import rpa
from atomx.numerics.bspline.convol import ConvolCache
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from docs.nist_p0 import la as ci
from docs.nist_spin import la as base
from docs.non_xas import rixs

CORE = ((4, 2), (4, -3))
MODELS = ("TDA", "VSDT", "outer", "core", "two_free")
HISTORY = Path(ci.__file__).with_suffix(".json")


def spins(subshells):
    return [
        (*key, m)
        for key in subshells
        for m in range(1 - 2 * abs(key[1]), 2 * abs(key[1]), 2)
    ]


# A magnetic component is a†_p a_k; 2m_p=2m_k, i.e. total M=0.
TARGETS = [(p, k) for p in spins(ci.F) for k in spins(ci.P) if p[2] == k[2]]


def channels(j):
    """Orthonormal jj rows in the M=0 target basis, ordered by the CI ph keys."""
    pairs = rpa.ph_pairs_for(ci.P, ci.F, 2 * j, 1)
    rows = np.zeros((len(pairs), len(TARGETS)))
    for r, (p, h) in enumerate(pairs):
        for m, w in rpa._ph_tensor(p[1], h[1], 2 * j):
            rows[r, TARGETS.index(((*p, m), (*h, m)))] = w
    return pairs, rows


def angular_blocks(operator):
    u = np.vstack([channels(j)[1] for j in range(1, 6)])
    ci.check(u.T @ u - np.eye(len(TARGETS)), "target completeness")
    blocks = {}
    back = np.zeros_like(operator)
    for j in range(1, 6):
        _, rows = channels(j)
        blocks[j] = rows @ operator @ rows.T
        back += rows.T @ blocks[j] @ rows
    return blocks, ci.check(back - operator, "inter-J mixing")


def particles(energies, cap):
    layout = defaultdict(list)
    for key, energy in energies.items():
        if energy <= cap:
            layout[key[1]].append(key)
    if any(keys[0] != (100, k) for k, keys in layout.items()) or not all(
        k in layout for _, k in ci.VIR
    ):
        raise ValueError("missing lowest radial channels")
    return dict(layout)


def pair_integrals(orb, data, layout):
    """Return <a b||i j> for every radial b of κ, with m_b=Mij−m_a."""
    convol = ConvolCache(data)
    columns = {
        k: np.stack([orb[b] for b in keys], axis=1) for k, keys in layout.items()
    }

    @cache
    def source(x, y, a, rank):
        vp, vq = rpa._hole_potential(orb[y], orb[a], convol, rank)
        return vp @ orb[x][0], vq @ orb[x][1]

    @cache
    def radial(x, y, a, rank, k):
        vp, vq = source(x, y, a, rank)
        p, q = columns[k]
        return p @ vp + q @ vq

    @cache
    def element(i, j, a, k):
        m = i[2] + j[2] - a[2]
        v = np.zeros(len(layout[k]))
        # <a b||i j> = <j i|b a> - <i j|b a>, real orbitals.
        for x, y, phase in ((j, i, 1.0), (i, j, -1.0)):
            for rank, c in two_body_angular(*x[1:], *y[1:], k, m, *a[1:]):
                v += phase * c * radial(x[:2], y[:2], a[:2], rank, k)
        return v

    return element


def gram(coupling, denominators, weight=1.0):
    if not np.all(denominators < 0):
        raise ArithmeticError("intruder in external-pair denominator")
    matrix = coupling.T @ (
        (coupling / denominators) * np.asarray(weight).reshape(-1, 1)
    )
    return 0.5 * (matrix + matrix.T)


def external(energies, layout, get, *, holes=ci.OCC + CORE, active=ci.VIR):
    """Accumulate the outer valence and disjoint 4d-containing contributions."""
    occupied = spins(holes)
    virtuals = spins(active)
    n = len(TARGETS)

    def energy(s):
        return energies[s[:2]]

    omega = np.array([energy(p) - energy(k) for p, k in TARGETS])
    radial = {k: np.array([energies[b] for b in keys]) for k, keys in layout.items()}
    out = {}
    for core in (False, True):
        doubles = np.zeros((n, n))
        hole = np.zeros(n)
        particle = np.zeros(n)
        cross = np.zeros((n, n))
        ground = 0.0
        margin = np.inf
        for i, j in combinations(occupied, 2):
            if (i[:2] in CORE or j[:2] in CORE) != core:
                continue
            hole_rows = [t for t, (p, k) in enumerate(TARGETS) if k in (i, j)]
            for a in virtuals:
                mb = i[2] + j[2] - a[2]
                parity = rpa._parity(i[1]) * rpa._parity(j[1]) * rpa._parity(a[1])
                for kb, eb in radial.items():
                    if abs(mb) >= 2 * abs(kb) or rpa._parity(kb) != parity:
                        continue
                    first = (100, kb, mb)
                    # Ordered active × free pair. Divide by two if the reverse
                    # orientation occurs too. Remove internal valence doubles.
                    weight = np.ones(len(eb))
                    if first[:2] in active:
                        weight[0] = 0.5 if core else 0.0
                    if a == first:
                        weight[0] = 0.0
                    if len(weight) == 1 and weight[0] == 0:
                        continue
                    cost = energy(a) + eb - energy(i) - energy(j)
                    d = cost[:, None] - omega[None, :]
                    margin = min(margin, np.min(d[weight > 0]))
                    if margin <= 0:
                        raise ArithmeticError("intruder in external-pair denominator")
                    g = get(i, j, a, kb)[: len(eb)]
                    w = weight * g * g / cost
                    ground -= w.sum()
                    hole[hole_rows] += w.sum()
                    v = np.zeros_like(d)
                    for t, (p, k) in enumerate(TARGETS):
                        if a == p:
                            particle[t] += w.sum()
                            v[:, t] -= get(i, j, k, kb)[: len(eb)]
                        if first == p:
                            particle[t] += w[0]
                            v[0, t] += get(i, j, k, a[1])[0]
                        if i == k:
                            v[:, t] += get(p, j, a, kb)[: len(eb)]
                        if j == k:
                            v[:, t] -= get(p, i, a, kb)[: len(eb)]
                    mask = weight > 0
                    doubles += gram(v[mask], -d[mask], weight[mask])
        # Remaining 3p3h spectator overlap after removing the closed MP2
        # bubble and adding the two one-leg Pauli blockages. Here p and k
        # are distinguished external legs, so each free partner occurs once.
        for j in occupied:
            if (j[:2] in CORE) != core:
                continue
            for kb, eb in radial.items():
                if abs(j[2]) >= 2 * abs(kb) or rpa._parity(kb) != rpa._parity(j[1]):
                    continue
                start = int(not core and (100, kb) in active)
                if start == len(eb):
                    continue
                v = np.column_stack(
                    [
                        get(k, j, p, kb)[: len(eb)] if k != j else np.zeros(len(eb))
                        for p, k in TARGETS
                    ]
                )
                cost = omega[None, :] + eb[:, None] - energy(j)
                cross += gram(v[start:], -cost[start:])
        operator = doubles + np.diag(particle + hole) + cross
        blocks, error = angular_blocks(operator)
        out["core" if core else "outer"] = dict(
            blocks=blocks,
            inter_J_Ha=error,
            ground_Ha=float(ground),
            gap_Ha=float(margin),
            doubles=doubles,
            particle=np.diag(particle),
            hole=np.diag(hole),
            cross=cross,
        )
    return out


@cache
def angular_row(i, j, ka, kb):
    """One angular tensor per hole pair and particle κ pair, two radial legs free."""
    terms = {}
    values = []
    ground = len(TARGETS)
    nrow = 0
    mset = range(1 - 2 * abs(ka), 2 * abs(ka), 2)
    for h, l in product(spins([i]), spins([j])):
        if i == j and h >= l:
            continue
        jobs = [(ground, h, l, 1.0)]
        for t, (p, k) in enumerate(TARGETS):
            if h == k:
                jobs.append((t, p, l, 1.0))
            if l == k:
                jobs.append((t, p, h, -1.0))
        for ma in mset:
            mb = h[2] + l[2] - ma
            if abs(mb) >= 2 * abs(kb):
                continue
            for t, x, y, s in jobs:
                for u, v, phase in ((x, y, s), (y, x, -s)):
                    for rank, w in two_body_angular(ka, ma, kb, mb, *u[1:], *v[1:]):
                        ix = terms.setdefault((u[:2], v[:2], rank), len(terms))
                        values.append((nrow, t, ix, phase * w))
            nrow += 1
    mat = np.zeros((nrow, ground + 1, len(terms)))
    for r, t, ix, x in values:
        mat[r, t, ix] += x
    return tuple(terms), mat


def free_pairs(orb, data, eps, layout, holes=ci.OCC + CORE):
    """Additional two-free-particle sector with a radial Gram contraction."""
    conv = ConvolCache(data)
    orbitals = {k: [p for p in keys if p not in ci.VIR] for k, keys in layout.items()}
    parts = {
        k: np.stack([orb[b] for b in keys], axis=2)
        for k, keys in orbitals.items()
        if keys
    }
    ene = {k: np.array([eps[b] for b in keys]) for k, keys in orbitals.items()}

    @cache
    def fields(x, y, k):
        return rpa.build_slater_rk_bilinear(*orb[x], *orb[y], data, k, cache=conv)

    energies = np.array([eps[p[:2]] - eps[k[:2]] for p, k in TARGETS] + [0.0])
    groups = {v: np.flatnonzero(energies == v) for v in np.unique(energies)}
    n = len(TARGETS)
    doubles = np.zeros((n, n))
    hole = np.zeros(n)
    margin = np.inf
    closed = 0.0
    for ka, kb in combinations_with_replacement(parts, 2):
        weight = 0.5 if ka == kb else 1.0
        pair_energy = (ene[ka][:, None] + ene[kb][None, :]).ravel()
        parity = rpa._parity(ka) * rpa._parity(kb)

        @cache
        def table(x, y, k, ka=ka, kb=kb):
            return rpa.compute_slater_rk_table(
                fields(x, y, k), *parts[ka], *parts[kb]
            ).ravel()

        for i, j in combinations_with_replacement(holes, 2):
            if rpa._parity(i[1]) * rpa._parity(j[1]) != parity:
                continue
            terms, mat = angular_row(i, j, ka, kb)
            if not terms:
                continue
            rho = np.array([table(*key) for key in terms])
            d = pair_energy - eps[i] - eps[j]
            margin = min(margin, d.min() - energies.max())
            if margin <= 0:
                raise ArithmeticError("intruder in two-free sector")
            res = np.zeros((n + 1, n + 1))
            for omega, cols in groups.items():
                gr = (rho / (omega - d)) @ rho.T
                z = (mat[:, cols] @ gr).transpose(1, 0, 2).reshape(len(cols), -1)
                res[cols, :] = weight * (
                    z @ mat.transpose(1, 0, 2).reshape(n + 1, -1).T
                )
            doubles += 0.5 * (res[:n, :n] + res[:n, :n].T)
            closed += res[n, n]
            for t, (_, k) in enumerate(TARGETS):
                hole[t] -= res[n, n] * ((i, j).count(k[:2])) / (2 * abs(k[1]))
        table.cache_clear()
    fields.cache_clear()
    op = doubles + np.diag(hole)
    blocks, err = angular_blocks(op)
    return dict(
        blocks=blocks,
        inter_J_Ha=err,
        gap_Ha=margin,
        ground_Ha=closed,
        hole=np.diag(hole),
        doubles=doubles,
        particle=np.zeros_like(op),
        cross=np.zeros_like(op),
    )


def direct_triples(energies, layout, get, holes, active):
    """Small-space oracle. Explicitly attach each external spectator to every double."""
    n = len(TARGETS)
    occ = sorted(spins(holes))
    pool = sorted(spins([key for keys in layout.values() for key in keys]))
    triples = defaultdict(lambda: np.zeros(n))
    closed = 0.0

    def energy(x):
        return energies[x[:2]]

    for i, j in combinations(occ, 2):
        for a, b in combinations(pool, 2):
            if i[2] + j[2] != a[2] + b[2]:
                continue
            if a[:2] not in active and b[:2] not in active:
                continue
            if (
                i[:2] in ci.OCC
                and j[:2] in ci.OCC
                and a[:2] in active
                and b[:2] in active
            ):
                continue
            value = get(i, j, a, b[1])[layout[b[1]].index(b[:2])]
            closed += value**2 / (energy(i) + energy(j) - energy(a) - energy(b))
            for t, (p, k) in enumerate(TARGETS):
                if p in (a, b) or k in (i, j):
                    continue
                pp = tuple(sorted((p, a, b)))
                hh = tuple(sorted((k, i, j)))
                parity = sum(x < p for x in (a, b)) + sum(x < k for x in (i, j))
                triples[pp, hh][t] += (-1) ** parity * value
    gaps = np.array([sum(map(energy, p)) - sum(map(energy, h)) for p, h in triples])
    omega = np.array([energy(p) - energy(k) for p, k in TARGETS])
    return gram(
        np.stack(list(triples.values())), omega[None, :] - gaps[:, None]
    ) - closed * np.eye(n)


def triple_check(eps, layout, get):
    h = (*ci.P, (4, 2))
    active = (*ci.F, (100, 2))
    mini = {k: layout[k][:count] for k, count in [(3, 1), (-4, 1), (2, 2)]}
    pieces = external(eps, mini, get, holes=h, active=active)
    compact = sum(
        p[key] for p in pieces.values() for key in ("particle", "hole", "cross")
    )
    direct = direct_triples(eps, mini, get, h, active)
    return dict(
        error_Ha=ci.check(compact - direct, "3p3h linked subtraction"),
        matrix_norm_Ha=np.linalg.norm(direct),
        cross_norm_Ha=np.linalg.norm(sum(p["cross"] for p in pieces.values())),
    )


def block_report(piece):
    return dict(
        ground_Ha=piece["ground_Ha"],
        min_denominator_magnitude_Ha=piece["gap_Ha"],
        inter_J_Ha=piece["inter_J_Ha"],
        blocks_eV={
            str(j): (h * HARTREE_EV).tolist() for j, h in piece["blocks"].items()
        },
        terms_eV={
            key: (piece[key] * HARTREE_EV).tolist()
            for key in ("particle", "hole", "cross", "doubles")
        },
    )


def dress(j, pairs, h, terms):
    order, _ = channels(j)
    ids = [pairs.index(pair) for pair in order]
    h = h.copy()
    h[np.ix_(ids, ids)] += sum(t["blocks"][j] for t in terms)
    ci.check(h - h.T, "dressed Hamiltonian")
    return h


def driven(orb, data, eps, particles, shift):
    block = rpa.solve_rpa(orb, data, eps, CORE, particles, 2, -1)
    a = HARTREE_EV * block.A
    delta = rixs.INCIDENT + shift
    distance = min(abs(np.linalg.eigvalsh(a) - delta))
    if distance <= 1:
        raise ArithmeticError("resolvent too close to a pole")
    source = np.array(
        [rpa.reduced_dipole(orb, data, p, c) for p, c in block.ph_pairs]
    ) / np.sqrt(3)
    matrix = delta * np.eye(len(a)) - a
    state = np.linalg.solve(matrix, source)
    err = ci.check(matrix @ state - source, "driven transition")
    return dict(zip(block.ph_pairs, state, strict=True)), dict(
        nearest_eV=distance, residual=err
    )


def calculate(ns, caps, solver):
    orb, data, eps, holes, e, df = base.setup(ns, max(caps))
    _, metric = build_dirac_matrices(ns, 3, 0, data)
    layouts = {cap: particles(e, cap) for cap in caps}
    get = pair_integrals(orb, data, layouts[max(caps)])
    proof = triple_check(eps, layouts[max(caps)], get)
    terms = {cap: external(eps, layouts[cap], get) for cap in caps}
    del get
    for cap in caps:
        terms[cap]["two_free"] = free_pairs(orb, data, eps, layouts[cap])
    indices, g = ci.integrals(orb, data)
    ham, error = ci.active_hamiltonian(orb, data, eps, indices, g)
    runs = {cap: {name: dict(levels={}, dims=[]) for name in MODELS} for cap in caps}
    triplets = {(cap, name): [] for cap in caps for name in MODELS}
    checks = []
    for j in range(6):
        pairs, a, _ = base.kernels(orb, data, eps, holes, e, j)
        full, q, bridge = ci.union(j, pairs, a, ham, indices, g)
        checks.append(bridge)
        for cap in caps:
            take = np.ones(len(q), dtype=bool)
            take[: len(pairs)] = [e[p] <= cap for p, _ in pairs]
            sub = [pair for i, pair in enumerate(pairs) if take[i]]
            for name in MODELS:
                use = take & ci.included("TDA" if name == "TDA" else "VSDT", q)
                run = runs[cap][name]
                run["dims"].append(int(sum(use)))
                if j == 0 and name in terms[cap]:
                    run["ground"] = runs[cap]["VSDT"]["ground"]
                    continue
                h = full[np.ix_(use, use)]
                if name in terms[cap]:
                    selected = [
                        terms[cap][key] for key in MODELS[2 : MODELS.index(name) + 1]
                    ]
                    h = dress(j, sub, h, selected)
                triplet = ci.solve(
                    j, sub, h, q[use], orb, metric[:ns, :ns], run, solver
                )
                if triplet is not None:
                    triplets[cap, name].append(triplet)
    for cap in caps:
        pool = [p for p in e if e[p] <= cap and p[1] in (1, -2, 3, -4)]
        pole, info, controls = rixs.root(orb, data, eps, pool, 2, 1)
        resolvents = {}
        for name in MODELS:
            run = runs[cap][name]
            shift = run["ground"]["shift_eV"]
            run["decay"] = base.decay(pole, triplets[cap, name], orb, data)
            run["pole_from_ground_eV"] = info["excitation_eV"] - shift
            if shift not in resolvents:
                resolvents[shift] = driven(orb, data, eps, pool, shift)
            alternative, proof_alt = resolvents[shift]
            if name == "TDA":
                alt = controls["full_zero_width"]
                ci.check(
                    np.array([v - alt[key] for key, v in alternative.items()]),
                    "resolvent spectral route",
                )
            run["coherent_pf"] = dict(
                base.decay(alternative, triplets[cap, name], orb, data), **proof_alt
            )
        runs[cap].update(
            initial=df,
            pole_vs_DF=info,
            bridge=checks,
            commutator_Ha=error,
            triple_check=proof,
            external={key: block_report(piece) for key, piece in terms[cap].items()},
        )
    return runs


def compare_films(main):
    models = {name: main[name]["decay"] for name in MODELS}
    models.update({f"{name}_pf": main[name]["coherent_pf"] for name in MODELS})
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


def comparison(main, films, checks, name, prior):
    def measures(case):
        s = main[case]["score"]
        return (
            s["mae_eV"],
            s["max_abs_eV"],
            s["interval_mae_eV"],
            abs(s["intervals"]["p3/2[5/2]"]["error_eV"]),
        )

    valid = all(
        checks[k]["passed"] and all(v["clear"] for v in main[k]["levels"].values())
        for k in (name, prior)
    )
    atomic = all(a < b for a, b in zip(measures(name), measures(prior), strict=True))
    line = films["summary"][name]["mae_d1_eV"] < films["summary"][prior]["mae_d1_eV"]
    spectra = True
    for scan in films["scans"].values():
        a, b = [scan["scores"][case]["absolute"] for case in (name, prior)]
        spectra &= bool(a["r"] > b["r"] and a["R"] < b["R"] and a["both_in_window"])
    return dict(
        valid=bool(valid),
        atomic=bool(valid and atomic),
        films=bool(valid and line and spectra),
        both=bool(valid and atomic and line and spectra),
    )


def baseline(main):
    archived = json.loads(HISTORY.read_text())["ns100_100Ha"]
    changes = {}
    for name in ("TDA", "VSDT"):
        old = archived[name]
        changes[name] = dict(
            max_eV=max(
                abs(v["energy_eV"] - old["levels"][base.label(k)]["energy_eV"])
                for k, v in main[name]["levels"].items()
            ),
            ratio_change=abs(main[name]["decay"]["ratio"] / old["decay"]["ratio"] - 1),
        )
        if not max(changes[name].values()) < 1e-7:
            raise ArithmeticError("TDA or VSDT changed")
    return changes


def compact(run):
    return dict(
        triple_check=run["triple_check"],
        external_checks={
            k: {
                field: v[field]
                for field in ("ground_Ha", "min_denominator_magnitude_Ha", "inter_J_Ha")
            }
            for k, v in run["external"].items()
        },
        **{
            name: dict(
                ground_shift_eV=run[name]["ground"]["shift_eV"],
                levels_eV={
                    base.label(k): v["energy_eV"]
                    for k, v in run[name]["levels"].items()
                },
                max_residual_Ha=max(
                    run[name]["ground"]["residual_Ha"],
                    *(v["residual_Ha"] for v in run[name]["levels"].values()),
                ),
                decay=run[name]["decay"],
                coherent_pf=run[name]["coherent_pf"],
            )
            for name in MODELS
        },
    )


def sources():
    source = Path(__file__).resolve().parents[2]
    paths = [
        Path(m.__file__).resolve()
        for m in (base, rixs, rpa, ci, ci.ci, ci.sparse_ci, ci.matrix, base.mbpt)
    ]
    paths.extend((Path(__file__).resolve(), HISTORY.resolve()))
    return {
        str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def report(path, solver="davidson"):
    initial = sources()
    table = base.read_asd(path)
    coarse = calculate(80, (100,), solver)[100]
    fine = calculate(100, (100, 200), solver)
    main = fine[100]
    changes = baseline(main)
    controls = {"ns80_100Ha": coarse, "ns100_200Ha": fine[200]}
    for run in (main, *controls.values()):
        for name in MODELS:
            run[name]["score"] = base.score(run[name]["levels"], table)
    checks = {
        name: base.convergence(name, main, list(controls.values())) for name in MODELS
    }
    films = compare_films(main)
    tests = {
        name: {
            prior: comparison(main, films, checks, name, prior)
            for prior in ("TDA", "VSDT")
        }
        for name in MODELS[2:]
    }
    for name in MODELS:
        shift = HARTREE_EV * sum(
            main["external"][key]["ground_Ha"]
            for key in MODELS[2 : MODELS.index(name) + 1]
        )
        main[name]["common_MP2_eV"] = shift
        main[name]["ground_with_common_eV"] = main[name]["ground"]["shift_eV"] + shift
        for row in main[name]["levels"].values():
            row["with_common_eV"] = row.pop("relative_to_DF_eV") + shift
        main[name]["levels"] = {
            base.label(k): v for k, v in sorted(main[name]["levels"].items())
        }
    if sources() != initial:
        raise RuntimeError("source change during the solve")
    return dict(
        baseline="6e1503d9",
        solver=solver,
        source_sha256=initial,
        NIST_url=base.SOURCE,
        NIST_sha256=base.TSV_SHA,
        NIST_cm1={base.label(k): v for k, v in table.items()},
        previous=changes,
        ns100_100Ha=main,
        controls={tag: compact(run) for tag, run in controls.items()},
        convergence=checks,
        films=films,
        comparisons=tests,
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
    print(data["comparisons"], data["convergence"], data["films"]["summary"])
