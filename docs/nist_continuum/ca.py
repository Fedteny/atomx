"""Ca K Auger residual ion channels. Run with python -m docs.nist_continuum.ca."""

import hashlib
import json
import os
import resource
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations_with_replacement
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atomx.angular import csf_hamiltonian as angular
from atomx.config.csf import enumerate_jj_csfs
from atomx.methods import compact_poles as cp
from atomx.methods import hole_self_energy as se
from atomx.methods import mbpt
from atomx.physics.csf import matrix
from atomx.properties.transitions import kl_channels as channels
from atomx.properties.transitions import kl_lifetime as lt
from docs.nist_mixed import ca as old

EV = old.EV
TAGS = ("filled", "centroid", "resolved", "valence", "incoherent", "coherent")
KAPPAS = (-1, 1, -2, 2, -3)
PRIOR = Path(old.__file__).with_suffix(".json")
FROZEN = "f293a63dec2d6f1f5650186a14d22f5a84815d3d4d3ef5a14ee87ea8babdded6"


def previous():
    data = PRIOR.read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN:
        raise ValueError("changed previous spectrum archive")
    return json.loads(data)


def targets(subshells):
    """Complete J multiplets for all 18-electron double holes."""
    labels = {v: k for k, v in old.LABELS.items()}
    donor = [s for s in subshells if labels[s.label] != "K"]
    blocks = defaultdict(list)
    for a, b in combinations_with_replacement(donor, 2):
        pair = a.label, b.label
        holes = pair.count(old.LABELS["N1"])
        occ = [
            replace(s, occupation=2 * abs(s.kappa) - pair.count(s.label))
            for s in subshells
        ]
        target = {s.label: s.occupation for s in occ if s.occupation}
        prefix = old.breit.breit_ci.configuration_string_of(
            [s for s in occ if s.occupation]
        )
        terms = [
            c
            for c in enumerate_jj_csfs(prefix)
            if {s.label: s.occupation for s in c.subshells if s.occupation} == target
        ]
        count = 2 * abs(a.kappa) * (2 * abs(b.kappa) - (a == b)) // (1 + (a == b))
        if (
            sum(target.values()) != 18
            or sum(c.total_J2 + 1 for c in terms) != count
            or len({c.total_J2 for c in terms}) != len(terms)
            or (a == b and any(c.total_J2 % 4 for c in terms))
        ):
            raise ArithmeticError("incomplete two-hole ion")
        for c in terms:
            blocks[c.total_J2, c.parity, holes].append((c, a, b))
    if sum((j + 1) * len(v) for (j, p, h), v in blocks.items()) != 153:
        raise ArithmeticError("require all C(18,2) two-hole states")
    return blocks


def angular_tables(parent, blocks):
    # Compare the magnetic trace for each donor pair with the independent
    # recoupled direct/exchange sum, including interference and Pauli zeros.
    norms = defaultdict(lambda: np.zeros((2, 2)))
    tables = {}
    for key, rows in blocks.items():
        tables[key] = {}
        for k in KAPPAS:
            values = []
            for c, a, b in rows:
                pair = (a.n, a.kappa), (b.n, b.kappa)
                mat = channels.magnetic_coefficients(
                    parent, angular.csf_signature(c), pair, k
                )
                norms[a.label, b.label, k] += mat.T @ mat
                values.append(mat)
            if np.any(values):
                tables[key][k] = np.array(values)
    err = 0.0
    for rows in blocks.values():
        for _, a, b in rows:
            for k in KAPPAS:
                for x, y in (
                    ((1.0, 0.0), (0.0, 1.0), (1.0, -1.0)) if a != b else ((1.0, 1.0),)
                ):
                    d = {a.l: x} if a.l in mbpt._allowed_k_range(b.kappa, k) else {}
                    e = {b.l: y} if b.l in mbpt._allowed_k_range(a.kappa, k) else {}
                    trace = se._weights(a.kappa, b.kappa, -1, k, d, e, a == b)
                    err = max(
                        err,
                        abs(
                            np.array([x, y]) @ norms[a.label, b.label, k] @ [x, y]
                            - trace
                        ),
                    )
    if not err < 1e-11:
        raise ArithmeticError(f"magnetic/6j closure {err}")
    return tables, err


def projection(r, initial):
    """Exclude *all* K-model radial spinors, d partners included."""
    extra = [
        SimpleNamespace(kappa=k, label=f"{n}d{k}", n=n)
        for k in old.SHELL_D
        for n in (3, 4, 5)
    ]
    orbital_energies = dict(r.orbital_energies)
    raw = dict(r.orbitals_raw)
    for k in old.SHELL_D:
        raw[k] = []
    for s in extra:
        raw[s.kappa].append((*initial["blocks"]["K1"]["waves"][s.n, s.kappa], 1.0))
        orbital_energies[s.label] = initial["info"]["roots_Ha"][str(s.kappa)][s.n - 3]
    return SimpleNamespace(
        _bsp_data=r._bsp_data,
        subshells=list(r.subshells) + extra,
        orbitals_raw=raw,
        orbital_energies=orbital_energies,
    )


def fields(r, cache):
    """Stream the eight fixed shell operators once, then weight by occupations."""

    def build(occ):
        density = SimpleNamespace(
            _bsp_data=r._bsp_data,
            Z=r.Z,
            subshells=[
                replace(s, occupation=q) for s, q in zip(r.subshells, occ, strict=True)
            ],
            orbitals_raw=r.orbitals_raw,
            _nuclear_potential=r._nuclear_potential,
        )
        return mbpt._build_closed_shell_focks(
            density, KAPPAS, cache=cache, potential_mode="VN", factored_exchange=True
        )

    n = len(r.subshells)
    base = build(np.zeros(n))
    maps = {k: np.empty((n, *h.shape)) for k, (h, s) in base.items()}
    for i, unit in enumerate(np.eye(n)):
        for k, (h, _) in build(unit).items():
            maps[k][i] = h - base[k][0]

    def at(k, occ, charge=2):
        if not (abs(sum(occ) - 20 + charge) < 1e-10 and min(occ) >= 0):
            raise ValueError("wrong scattering charge")
        h, s = base[k]
        return h + np.einsum("i,ijk->jk", occ, maps[k]), s

    check = np.array([2 * abs(s.kappa) for s in r.subshells], float)
    check[1:5] -= 0.5
    err = 0.0
    for k, (h, s) in build(check).items():
        f, t = at(k, check)
        err = max(err, np.max(abs(h - f)), np.max(abs(s - t)))
    if not err < 1e-8:
        raise ArithmeticError("shell field replay")
    return at, err


def ladder(project, k, H, S):
    occ, states = mbpt._virtual_basis_from_fock(project, k, H, S, None, True)
    rows = [t for t in states if t[2] > 0]
    vec = np.column_stack([np.r_[p, q] for p, q, _ in occ + rows])
    err = np.max(abs(vec.T @ S @ vec - np.eye(len(occ + rows))))
    if not err < 1e-7:
        raise ArithmeticError("lost continuum projection")
    p, q, e = zip(*rows, strict=True)
    return np.column_stack(p), np.column_stack(q), np.array(e), err


def refined(r, initial):
    from scipy.interpolate import BSpline

    from atomx.numerics.bspline.basis import prepare_bspline_data

    ws = r._bsp_data
    if ws["ksp"] != ws["ksq"]:
        raise ValueError("expected equal-order orbitals")
    waves = initial["blocks"]["K1"]["waves"]
    co = np.column_stack([v for pair in waves.values() for v in pair])
    original = BSpline(ws["t"], co, ws["ks"] - 1)
    knots = np.unique(ws["t"])
    spline = original
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        if a < 16.0:
            for x in np.linspace(a, b, 1 + int(np.ceil((b - a) / 0.1)))[1:-1]:
                spline = spline.insert_knot(x)
    remesh = prepare_bspline_data(spline.t, spline.c.shape[0], ws["ks"])
    pts = remesh["gr"].ravel()
    err = np.max(abs(original(pts) - spline(pts)))
    if not err < 1e-11:
        raise ArithmeticError("spinor insertion")
    basis = {
        k: (spline.c[:, 2 * i].copy(), spline.c[:, 2 * i + 1].copy())
        for i, k in enumerate(waves)
    }
    raw = defaultdict(list)
    for s in r.subshells:
        raw[s.kappa].append((*basis[s.n, s.kappa], s.occupation))
    rr = SimpleNamespace(
        _bsp_data=remesh,
        _nuclear_potential=r._nuclear_potential,
        Z=r.Z,
        subshells=r.subshells,
        orbital_energies=r.orbital_energies,
        orbitals_raw=dict(raw),
    )
    return (
        rr,
        dict(
            info=initial["info"],
            blocks=dict(
                K1=dict(waves=basis, signatures=initial["blocks"]["K1"]["signatures"])
            ),
        ),
        err,
    )


def continuum(r, initial, cache, matrices):
    start = time.perf_counter()
    block = initial["blocks"]["K1"]
    waves = block["waves"]
    blocks = targets(r.subshells)
    tables, closure = angular_tables(block["signatures"][0], blocks)
    # Thresholds precede all post-DF and continuum terms.
    means = defaultdict(lambda: np.zeros(2))
    for key, rows in blocks.items():
        identity = tuple(angular.csf_signature(c).key for c, _, _ in rows)
        if key in matrices:
            if matrices[key][0] != identity:
                raise ArithmeticError("changed ionic basis after knot insertion")
            T = matrices[key][1]
        else:
            ham = matrix.build_ci_matrix(
                [c for c, a, b in rows],
                waves,
                None,
                r._bsp_data,
                r.Z,
                r._bsp_data["ns"],
                nuclear_potential=r._nuclear_potential,
                convol_cache=cache,
            )
            matrix._reset_memo()
            T = np.eye(len(rows)) * initial["info"]["ledger_Ha"]["DF"] - ham
            if not np.max(abs(T - T.T)) < 1e-10 or min(np.linalg.eigvalsh(T)) <= 0:
                raise ArithmeticError("invalid residual ion")
            matrices[key] = identity, T
        for (c, a, b), t in zip(rows, T.diagonal(), strict=True):
            means[a.label, b.label] += (c.total_J2 + 1) * np.array([t, 1])
    project = projection(r, initial)
    at, field_error = fields(r, cache)
    raw = {
        s.label: se._Shell(*waves[s.n, s.kappa], s.kappa, r.orbital_energies[s.label])
        for s in r.subshells
    }
    h = raw[old.LABELS["K"]]
    pots = {
        s.label: cp._potential(h, raw[s.label], s.l, cache) for s in r.subshells[1:]
    }

    vertices = {
        (a, b): (raw[b].p @ p, raw[b].q @ q) for a, (p, q) in pots.items() for b in pots
    }

    def radial(a, b):
        return vertices[a.label, b.label]

    values = {tag: np.zeros((3, 2)) for tag in TAGS}
    out = []
    filled = {}
    gram = rotation = 0.0
    for key, rows in blocks.items():
        j, parity, num = key
        T = matrices[key][1]
        d, v = np.linalg.eigh(T)
        if np.max(abs(T @ v - v * d)) > 1e-10:
            raise ArithmeticError("residual ion CI")
        populations = np.array(
            [
                [
                    2 * abs(s.kappa) - (a.label, b.label).count(s.label)
                    for s in r.subshells
                ]
                for _, a, b in rows
            ]
        )
        targets_by_J = dict(
            J2=j,
            parity=parity,
            holes_4s=num,
            threshold_matrix_Ha=T.tolist(),
            donors=[[a.label, b.label] for c, a, b in rows],
            roots=[],
        )
        out.append(targets_by_J)
        for mixed, times, vectors in [
            (False, T.diagonal(), np.eye(len(rows))),
            (True, d, v),
        ]:
            for i, t in enumerate(times):
                vec = vectors[:, i]
                occ = (vec**2) @ populations
                case = dict(
                    mixed=mixed,
                    threshold_Ha=t,
                    vector=vec.tolist(),
                    occupation=occ.tolist(),
                    waves=[],
                )
                targets_by_J["roots"].append(case)
                for k, angles in tables[key].items():
                    if not mixed and not np.any(angles[i]):
                        continue
                    p, q, e, err = ladder(project, k, *at(k, occ))
                    gram = max(gram, err)
                    amplitudes = []
                    for angle, (_, a, b) in zip(angles, rows, strict=True):
                        direct, exchange = radial(a, b), radial(b, a)
                        amplitudes.append(
                            angle
                            @ np.array([u @ p + w @ q for u, w in (direct, exchange)])
                        )
                    amplitudes = np.array(amplitudes)
                    strength, without = channels.residual_strength(amplitudes, vec)
                    record = dict(
                        kappa=k,
                        positive_roots=len(e),
                        bounds_Ha=[e[0], e[-1]],
                        spacing_Ha=e[np.searchsorted(e, t)]
                        - e[np.searchsorted(e, t) - 1],
                    )
                    case["waves"].append(record)
                    if mixed:
                        check = np.einsum("ij,imr->jmr", vectors, amplitudes)
                        rotation = max(
                            rotation,
                            np.max(
                                abs(
                                    np.sum(check**2, axis=(0, 1))
                                    - np.sum(amplitudes**2, axis=(0, 1))
                                )
                            ),
                        )
                        terms = [("coherent", strength, t), ("incoherent", without, t)]
                    else:
                        terms = [("valence", strength, t)]
                        if not num:
                            _, a, b = rows[i]
                            m = means[a.label, b.label]
                            case["centroid_Ha"] = m[0] / m[1]
                            if k not in filled:
                                full = np.array([2 * abs(s.kappa) for s in r.subshells])
                                filled[k] = ladder(project, k, *at(k, full, charge=0))
                            fp, fq, fe, fg = filled[k]
                            gram = max(gram, fg)
                            amp = angles[i] @ np.array(
                                [
                                    u @ fp + w @ fq
                                    for u, w in (radial(a, b), radial(b, a))
                                ]
                            )
                            pv, width = se.box_pv(
                                fe, np.sum(amp**2, axis=0), m[0] / m[1]
                            )
                            record["filled_eV"] = [-pv * EV, width * EV]
                            values["filled"][0] += record["filled_eV"]
                            terms.extend(
                                [
                                    ("resolved", strength, t),
                                    ("centroid", strength, m[0] / m[1]),
                                ]
                            )
                    for name, w, threshold in terms:
                        pv, gamma = se.box_pv(e, w, threshold)
                        increment = np.array([-pv, gamma]) * EV
                        record[name + "_eV"] = increment.tolist()
                        values[name][num] += increment
    if rotation > 1e-11:
        raise ArithmeticError("ionic rotation")
    return dict(
        blocks=out,
        terms_eV={k: v.tolist() for k, v in values.items()},
        rotation=rotation,
        labels=[s.label for s in r.subshells],
        angular_error=closure,
        gram=gram,
        field_error=field_error,
        continuum_s=time.perf_counter() - start,
    )


def solve(ns, initial):
    r, row = old.sat.ca.state("Ca", ns, "K", False)
    if (
        row["spinor_sha256"] != initial["info"]["spinor_sha256"]
        or old.sat.grid_hash(r._bsp_data) != initial["info"]["grid_sha256"]
    ):
        raise ValueError("K identity drift")

    def run(rr, state, matrices, err):
        cache = se.ConvolCache(rr._bsp_data)
        try:
            data = continuum(rr, state, cache, matrices)
            data.update(
                insertion_error=err,
                ns=rr._bsp_data["ns"],
                grid=old.sat.grid_hash(rr._bsp_data),
            )
            return data
        finally:
            cache.release_shared_banks()

    matrices = {}
    first = run(r, initial, matrices, 0.0)
    rr, state, err = refined(r, initial)
    return dict(native=first, refined=run(rr, state, matrices, err))


def indicators(row):
    return dict(
        **row["predicted_peaks_eV"],
        KM23=row["beta_eV"],
        width2=row["principal"]["L1"]["fwhm"],
        width3=row["principal"]["L3"]["fwhm"],
        fluorescence=row["yield_integral"],
    )


def shifts(row, reference):
    a, b = map(indicators, (row, reference))
    return {k: a[k] - b[k] for k in a}


def changes_ok(delta, energy, y):
    return all(
        abs(v) < (y if k == "fluorescence" else energy) for k, v in delta.items()
    )


def replace_k(states, terms, depth):
    """Replace both parts, and only those parts, of the old K self energy."""
    state = states["K"]
    old_K = states["neutral"]["info"]["holes"]["K"]
    block = state["blocks"]["K1"]
    corrections = channels.spectator_factors(block["signatures"]) @ terms
    H = block["H"] + np.diag(corrections[:, 0] - old_K["shift_eV"])
    new_state = {**state, "blocks": {"K1": {**block, "H": H}}}
    levels = old.levels({**states, "K": new_state}, depth)
    e, v, _ = levels["K1"]
    widths = corrections[: len(e), 1]
    gamma = v.T @ (widths[:, None] * v)
    levels["K1"] = (e, v, gamma)
    report = dict(
        projected_eV=corrections[: len(e)].tolist(),
        width_offdiag_eV=np.max(abs(gamma - np.diag(gamma.diagonal()))),
        Auger_eV=gamma.diagonal().tolist(),
        energy_eV=e.tolist(),
        preparation=(v[0] ** 2).tolist(),
    )
    return levels, report


def evaluate(ns, s, data):
    start = time.perf_counter()
    archive = previous()["cases"][str(ns)]
    original, mats, error = old.branches(s, (2, 3))
    beta = EV * (
        sum(s["K"]["info"]["ledger_Ha"].values())
        - sum(sum(s[h]["info"]["ledger_Ha"].values()) for h in ("M2", "M3")) / 2
    )
    if abs(beta - archive["beta_center_eV"]) > 1.0e-9:
        raise ValueError("changed search windows")
    spectra = {}
    replay = {}
    for d, tag in ((2, "two_d"), (3, "full")):
        row = old.spectrum(original[d], mats[d], "full", beta)
        replay[tag] = shifts(row, archive["spectra"][tag])
        if not changes_ok(replay[tag], 1e-6, 1e-8):
            raise ArithmeticError("previous chain failed")
        spectra[f"old_{d}"] = row
    previous_s = time.perf_counter() - start
    blocks = {k: v for state in s.values() for k, v in state["blocks"].items()}
    idx = {
        k: lt.expand(b["signatures"])
        for k, b in blocks.items()
        if k == "K1" or old.allowed("K1", k)
    }
    levels, rates, initial = {}, {}, {}
    for grid, results in data.items():
        for tag, terms in results["terms_eV"].items():
            for depth in (2, 3) if tag in ("valence", "coherent") else (3,):
                name = f"{grid}_{tag}_{depth}"
                levels[name], initial[name] = replace_k(s, np.array(terms), depth)
                rates[name] = {k: v for k, v in mats[depth].items() if k[0] != "K1"}
    # All modes and energies are recomputed for transitions affected by
    # K replacement. Lower matrices are unchanged and shared read-only.
    for b in idx:
        if b == "K1":
            continue
        updated, err = old.transition("K1", b, blocks, idx, levels, s["K"]["ws"])
        error = max([error, *err.values()])
        for (name, mode), d in updated.items():
            rates[name]["K1", b, mode] = d
    for name, level in levels.items():
        if set(rates[name]) != set(mats[3]):
            raise ArithmeticError("radiative coverage drift")
        save = ns == 200 and name in ("native_valence_3", "refined_coherent_3")
        spectra[name] = old.spectrum(level, rates[name], "full", beta, save=save)
    return dict(
        states={k: value["info"] for k, value in s.items()},
        spectra=spectra,
        projection=initial,
        radial_error=error,
        branches=len(mats[3]),
        replay=replay,
        old_s=previous_s,
        replacement_s=time.perf_counter() - start - previous_s,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def score(cases, reference):
    direct = {k: v["direct_eV"] for k, v in reference["lines"].items()}
    theory = old.sat.line_score(
        {k: v["theory_eV"] for k, v in reference["lines"].items()}, direct
    )
    obs = old.observations()

    def errors(row):
        scores = old.sat.line_score(row["predicted_peaks_eV"], direct)
        r = indicators(row)
        scores["errors_eV"].update(
            KM23=r["KM23"] - obs["km"]["direct_eV"],
            width2=r["width2"] - obs["cf"]["KL2"][0],
            width3=r["width3"] - obs["cf"]["KL3"][0],
        )
        scores["yield_error"] = r["fluorescence"] - obs["fluor"]["value"]
        return scores

    report = {"NIST": theory}
    for ns, case in cases.items():
        report[ns] = {tag: errors(s) for tag, s in case["spectra"].items()}

    validation = {}
    for mode in ("valence", "coherent"):
        for grid in ("native", "refined"):
            d2, d3 = [f"{grid}_{mode}_{n}" for n in (2, 3)]
            deltas = {
                n: shifts(c["spectra"][d2], c["spectra"][d3]) for n, c in cases.items()
            }
            deltas.update(
                {
                    f"grid_{d}": shifts(
                        cases["160"]["spectra"][d], cases["200"]["spectra"][d]
                    )
                    for d in (d2, d3)
                }
            )
            tests = dict(
                numerical=all(
                    changes_ok(delta, 0.01, 0.001) for delta in deltas.values()
                )
            )
            for n in cases:
                data = report[n][d3]
                e = data["errors_eV"]
                prev = report[n]["old_3"]["errors_eV"]
                tests[n] = dict(
                    kl=all(
                        abs(e[k]) < abs(ref[k])
                        for k in ("KL2", "KL3", "splitting")
                        for ref in (prev, theory["errors_eV"])
                    ),
                    km=abs(e["KM23"]) <= abs(prev["KM23"]),
                    widths=all(
                        abs(e["width" + i]) <= obs["cf"]["KL" + i][1]
                        for i in ("2", "3")
                    ),
                    fluorescence=abs(data["yield_error"])
                    <= obs["fluor"]["uncertainty"],
                )
            validation[f"{grid}_{mode}"] = dict(changes=deltas, tests=tests)
        for n, c in cases.items():
            a, b = [f"{grid}_{mode}_3" for grid in ("refined", "native")]
            diff = shifts(c["spectra"][a], c["spectra"][b])
            x, y = [
                np.array(c["projection"][name]["projected_eV"])[0] for name in (a, b)
            ]
            validation[f"insertion_{mode}_{n}"] = dict(
                changes=diff,
                pair_eV=(x - y).tolist(),
                passed=changes_ok(diff, 0.01, 0.001) and np.max(abs(x - y)) < 0.01,
            )
    return dict(scores=report, validation=validation)


def sources():
    from atomx.angular import mscheme, wigner
    from atomx.numerics.bspline import basis

    paths = [
        Path(m.__file__).resolve()
        for m in (
            channels,
            angular,
            mbpt,
            se,
            matrix,
            basis,
            mscheme,
            wigner,
            old.breit.breit_ci,
        )
    ]
    paths.extend(
        [
            Path(__file__).resolve(),
            PRIOR,
            Path(old.sat.ca.__file__).with_suffix(".json"),
        ]
    )
    root = old.sat.ca.xes.ROOT
    return old.sources() | {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def run():
    import scipy

    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise ValueError("set BLAS, OMP, Numba to one thread")
    start = time.perf_counter()
    cpu0 = sum(os.times()[:4])
    initial = sources()
    load = os.getloadavg()[0]
    prior = previous()
    with ProcessPoolExecutor(4) as pool:
        names = ("K", "M3", "L3", "M1", "N1", "M2", "L1", "L2", "neutral")
        work = {(n, h): pool.submit(old.build, n, h) for h in names for n in (200, 160)}
        states = {
            n: {h: work[n, h].result() for h in (*old.LABELS, "neutral")}
            for n in (160, 200)
        }
    scf_s = time.perf_counter() - start
    with ProcessPoolExecutor(2) as pool:
        jobs = {n: pool.submit(solve, n, s["K"]) for n, s in states.items()}
        data = {n: j.result() for n, j in jobs.items()}
    auger_s = time.perf_counter() - start - scf_s
    with ProcessPoolExecutor(2) as pool:
        tasks = {
            str(n): pool.submit(evaluate, n, s, data[n]) for n, s in states.items()
        }
        cases = {n: t.result() for n, t in tasks.items()}
    for n, c in cases.items():
        c["continuum"] = data[int(n)]
    report = score(cases, prior["kl_reference"])
    if initial != sources():
        raise RuntimeError("source changed during calculation")
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing = dict(
        scf_s=scf_s,
        auger_s=auger_s,
        elapsed_s=time.perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu0,
        peak_child_KiB=peak,
        peak_parent_KiB=own,
        rss_upper_MiB=(4 * peak + own) / 1024,
        affinity=sorted(os.sched_getaffinity(0)),
        load1=[load, os.getloadavg()[0]],
    )
    return dict(
        cases=cases,
        sources=initial,
        report=report,
        timing=timing,
        observations=old.observations(),
        kl_reference=prior["kl_reference"],
        HARTREE_EV=EV,
        scipy=scipy.__version__,
        numpy=np.__version__,
    )


if __name__ == "__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, default=old._scalar, allow_nan=False, indent=1) + "\n"
    )
    print(result["timing"])
