"""Ca two-ended open-channel emission. Run with python -m docs.nist_dynamics.ca."""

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

from atomx.angular import csf_hamiltonian as ang
from atomx.config.csf import enumerate_jj_csfs
from atomx.constants import C_SQ
from atomx.methods import compact_poles as cp
from atomx.methods import hole_self_energy as se
from atomx.methods import mbpt
from atomx.numerics.bspline import shell_exchange
from atomx.physics.csf import matrix
from atomx.potentials.nuclear import make_nuclear_potential
from atomx.properties.transitions import auger_exchange
from atomx.properties.transitions import correlated_decay as decay
from atomx.properties.transitions import kl_lifetime as lt
from docs.nist_continuum import ca as previous
from docs.nist_mixed import ca as old

EV = old.EV
FROZEN = "3ff7e97fcd6efead3dedd6131c5b2ddf2543b28e6c4497578e29d5f2e2f5ea3e"
HOLES = ("K", "L1", "L2", "L3", "M1", "M2", "M3")


def baseline():
    data = Path(previous.__file__).with_suffix(".json").read_bytes()
    if hashlib.sha256(data).hexdigest() != FROZEN:
        raise ValueError("reference drift")
    return json.loads(data)


def parent():
    z, m, c = old.sat.ca.xes.PANEL["Ca"]
    if (z, m) != (20, 40):
        raise ValueError("expected calcium 40")
    return old.kl.ke._parent(z, c)


def reference(label):
    shell = [
        replace(s, occupation=s.occupation - int(s.label == old.LABELS[label]))
        for s in parent()
    ]
    return old.breit.csf_for(
        shell, "K" if label == "K" or label.endswith("1") else "L" + label[-1]
    )


def ionic_basis():
    """Partition by the residual active count, total J and parity."""
    core = [s for s in parent() if s.n <= 3]
    blocks = defaultdict(list)
    prefix = old.breit.breit_ci.configuration_string_of

    def add(occ, active, count):
        target = {(s.n, s.kappa): s.occupation for s in occ if s.occupation}
        for c in enumerate_jj_csfs(prefix([s for s in occ if s.occupation]) + active):
            found = {
                (s.n, s.kappa): s.occupation
                for s in c.subshells
                if s.occupation and (s.n, s.kappa) in CORE
            }
            if found == target:
                blocks[count, c.total_J2, c.parity].append(c)

    add(core, "", 0)
    for a in core:
        occ = [replace(s, occupation=s.occupation - (s == a)) for s in core]
        for extra in [" 4s1", " 3d1", " 4d1", " 5d1"]:
            add(occ, extra, 1)
    for a, b in combinations_with_replacement(core, 2):
        add(
            [replace(s, occupation=s.occupation - (s == a) - (s == b)) for s in core],
            " 4s2",
            2,
        )
    if any(
        sum((j + 1) * len(v) for (n, j, p), v in blocks.items() if n == i) != size
        for i, size in enumerate([1, 18 * 32, 153])
    ):
        raise ValueError("incomplete residual basis")
    return blocks


CORE = tuple((s.n, s.kappa) for s in parent() if s.n <= 3)


def residual(state, ws, hole):
    block = next(iter(state["blocks"].values()))
    waves = block["waves"]
    core = [s for s in parent() if s.n <= 3]
    raw = defaultdict(list)
    for s in core:
        raw[s.kappa].append((*waves[s.n, s.kappa], s.occupation))
    r = SimpleNamespace(
        Z=20,
        subshells=core,
        _nuclear_potential=make_nuclear_potential(20, "fermi", 40),
        _bsp_data=ws,
        orbitals_raw=dict(raw),
        orbital_energies={},
    )
    cache = se.ConvolCache(ws)

    def ham(csfs):
        out = matrix.build_ci_matrix(
            csfs,
            waves,
            None,
            ws,
            r.Z,
            ws["ns"],
            nuclear_potential=r._nuclear_potential,
            convol_cache=cache,
        )
        matrix._reset_memo()
        return out

    try:
        origin = state["info"]["ledger_Ha"]["DF"]
        if abs(ham([reference(hole)])[0, 0] - origin) > 1e-8:
            raise ArithmeticError("wrong initial orbital convention")
        groups = {}
        for key, csfs in ionic_basis().items():
            sig = [ang.csf_signature(c) for c in csfs]
            T = np.eye(len(csfs)) * origin - ham(csfs)
            if np.max(abs(T - T.T)) > 1e-10:
                raise ArithmeticError("non-Hermitian residual block")
            systems = {}
            for depth in (2, 3):
                indices = [
                    i
                    for i, s in enumerate(sig)
                    if max(n for n, k, q in s.pattern) <= depth + 2
                ]
                a = T[np.ix_(indices, indices)]
                d, v = np.linalg.eigh(a)
                if len(d) and np.max(abs(a @ v - v * d)) > 1e-9:
                    raise ArithmeticError("residual CI")
                u = np.zeros((len(csfs), len(d)))
                u[indices] = v
                systems[depth] = d, u
            groups[key] = (sig, systems)
    finally:
        cache.release_shared_banks()
    return r, groups


def positive(k, H, S, ws, waves):
    occ = (
        np.column_stack([np.r_[p, q] for (n, ka), (p, q) in waves.items() if ka == k])
        if any(ka == k for n, ka in waves)
        else np.empty((len(H), 0))
    )
    n = ws["ns"]
    if ws["ksq"] != ws["ksp"]:
        raise ValueError("require equal-order basis")
    solved = mbpt.solve_dirac(
        H, S, n, k, nsp=n, nsq=n, orthogonal_to=occ if occ.size else None
    )
    ids = np.where(solved.eigenvalues > -1.5 * C_SQ)[0]
    ids = ids[np.argsort(solved.eigenvalues[ids])][int(k > 0) :]
    positive = ids[solved.eigenvalues[ids] > 0]
    v = solved.coefficients[:, positive]
    all_vec = np.column_stack([occ, v])
    gram = np.max(abs(all_vec.T @ S @ all_vec - np.eye(all_vec.shape[1])))
    if not gram < 1e-7:
        raise ArithmeticError("lost orthogonal complement")
    return v[:n], v[n:], decay.BoxMeasure(solved.eigenvalues[positive]), gram


def extend(r, waves, dense):
    from scipy.interpolate import BSpline

    from atomx.numerics.bspline.basis import prepare_bspline_data

    ws = r._bsp_data
    k = ws["ks"]
    radius = ws["t"][-1]
    if radius != 75:
        raise ValueError("changed box")
    coefficients = np.column_stack([v for pair in waves.values() for v in pair])
    original = BSpline(ws["t"], coefficients, k - 1)
    f = original
    knots = np.unique(ws["t"])
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        for x in np.linspace(a, b, 1 + int(np.ceil(b - a)))[1:-1]:
            f = f.insert_knot(x)
    for x in np.linspace(radius - 0.15, radius - 0.01, 15):
        f = f.insert_knot(x)
    end = 600 if dense else 450
    t = np.r_[f.t[: -k + 1], np.arange(radius + 1.0, end, 1.0), np.full(k, end)]
    remesh = prepare_bspline_data(t, len(t) - k, k)
    co = np.zeros((len(t) - k, coefficients.shape[1]))
    co[: len(f.c) - k + 1] = f.c[: -k + 1]
    g = BSpline(t, co, k - 1)
    points = remesh["gr"].ravel()
    err = np.max(abs(original(points[points <= radius]) - g(points[points <= radius])))
    if not err < 1e-8 or np.any(g(points[points > radius])):
        raise ArithmeticError(f"changed bound wave {err}")
    basis = {
        x: (co[:, 2 * i].copy(), co[:, 2 * i + 1].copy()) for i, x in enumerate(waves)
    }
    raw = defaultdict(list)
    for s in r.subshells:
        raw[s.kappa].append((*basis[s.n, s.kappa], s.occupation))
    new = SimpleNamespace(**(vars(r) | dict(_bsp_data=remesh, orbitals_raw=dict(raw))))
    return new, basis, err


def ionic_fields(r, waves, kappas, cache):
    ws = r._bsp_data
    n = ws["ns"]
    p, q = map(np.stack, zip(*(waves[key] for key in CORE), strict=True))
    counts = np.array([float(2 * abs(k)) for _, k in CORE])
    pp, qq = shell_exchange.direct_field(p, q, counts, cache)
    for k in sorted(kappas):
        h, s = mbpt.build_dirac_matrices(n, k, r.Z, ws, r._nuclear_potential)
        h[:n, :n] += pp
        h[n:, n:] += qq
        for j, (_, b) in enumerate(CORE):
            h -= counts[j] * auger_exchange.exchange_block(ws, cache, k, b, p[j], q[j])
        if n > 500:
            cache.release_shared_banks()
        yield k, h, s


def mesh(r, block, dense, kappas, hole):
    waves = block["waves"]
    err = 0.0
    if dense:
        # Adapter for the previous exact two-component knot insertion.
        r, holder, err = previous.refined(r, dict(blocks={"K1": block}, info={}))
        waves = holder["blocks"]["K1"]["waves"]
    if hole == "M1":
        r, waves, delta = extend(r, waves, dense)
        err = max(err, delta)
    ws = r._bsp_data
    cache = se.ConvolCache(ws)
    try:
        ladders = {
            k: positive(k, h, s, ws, waves)
            for k, h, s in ionic_fields(r, waves, kappas, cache)
        }
    finally:
        cache.release_shared_banks()
    return (
        ws,
        waves,
        ladders,
        dict(
            ns=ws["ns"],
            insertion=err,
            grid=old.sat.grid_hash(ws),
            gram=max(v[-1] for v in ladders.values()),
            counts={str(k): len(t.e) for k, (_, _, t, g) in ladders.items()},
        ),
    )


def plans(state, groups):
    """Core spectator closure and explicit valence amplitudes are disjoint."""
    all_plans = {}
    kappas = set()
    for key, (sig, systems) in groups.items():
        count = key[0]
        if not any(np.any(d > 0) for d, _ in systems.values()):
            continue
        if count == 2:
            labels = sorted({s for b in state["blocks"].values() for s in b["labels"]})
            sources = {"ref_" + a: [ang.csf_signature(reference(a))] for a in labels}
        else:
            sources = {key: b["signatures"] for key, b in state["blocks"].items()}
        for name, initial in sources.items():
            for k, (radial, table) in decay.vertices(initial, sig, CORE).items():
                all_plans[key, name, k] = (radial, table)
                kappas.add(k)
    return all_plans, kappas


def contract(state, groups, plan, meshdata):
    ws, waves, ladders, info = meshdata
    cache = se.ConvolCache(ws)
    zero = time.perf_counter()
    try:
        # One dual radial source per ordered orbital triple/rank.
        radial = defaultdict(dict)
        need = defaultdict(set)
        for (_, _, k), (order, _) in plan.items():
            for h, a, b, j in order:
                need[h, a, j].add((b, k))
        for (h, a, j), pairs in need.items():
            p, q = cp._potential(
                se._Shell(*waves[h], h[1], 0.0),
                se._Shell(*waves[a], a[1], 0.0),
                j,
                cache,
            )
            for b, k in pairs:
                u, v, _, _ = ladders[k]
                radial[k][h, a, b, j] = waves[b][0] @ p @ u + waves[b][1] @ q @ v
    finally:
        cache.release_shared_banks()
    totals = {}
    weights = {}
    traces = defaultdict(float)
    for (key, name, k), (order, table) in plan.items():
        sig, systems = groups[key]
        source = np.stack([radial[k][v] for v in order])
        nf = len(sig)
        has_d = np.array(
            [a[1] in old.SHELL_D or b[1] in old.SHELL_D for h, a, b, j in order]
        )
        for mode in ("all", "no_d") if has_d.any() else ("all",):
            amplitudes = (
                table @ (source if mode == "all" else source * (~has_d)[:, None])
            ).reshape(nf, -1, len(source.T))
            for depth, (d, v) in systems.items():
                if depth == 2 and mode == "no_d":
                    continue
                n = (
                    1
                    if name.startswith("ref_")
                    else state["blocks"][name]["sizes"][depth - 1]
                )
                active = d > 0
                if not np.any(active):
                    continue
                roots = v[:, active].T @ amplitudes[:, :n].reshape(nf, -1)
                block = np.zeros((2, n, n))
                for t, y in zip(d[active], roots, strict=True):
                    pair = (k, t)
                    if pair not in weights:
                        weights[pair] = ladders[k][2].weights(t)
                    pv, g = weights[pair]
                    amp = y.reshape(n, -1)
                    block[0] -= (amp * pv) @ amp.T
                    sel = g > 0
                    side = amp[:, sel]
                    block[1] += (side * g[sel]) @ side.T
                for tag in [mode] if has_d.any() or depth == 2 else ["all", "no_d"]:
                    entry = tag, depth, name
                    totals.setdefault(entry, np.zeros_like(block))
                    totals[entry] += EV * block
                    if depth == 3:
                        traces[tag, name, key[0], k] += np.trace(block[1]) * EV
    output = {}
    diagnostic = {}
    for mode, depth in (("all", 2), ("all", 3), ("no_d", 3)):
        data = {}
        for name, b in state["blocks"].items():
            n = b["sizes"][depth - 1]
            val = totals.get((mode, depth, name), np.zeros((2, n, n)))
            core = np.array(
                [
                    totals.get((mode, depth, "ref_" + a), np.zeros((2, 1, 1)))[:, 0, 0]
                    for a in b["labels"][:n]
                ]
            ).T
            g = val + np.array([np.diag(x) for x in core])
            err = np.max(abs(g - g.transpose(0, 2, 1)))
            if not err < 1e-10 or np.min(np.linalg.eigvalsh(g[1])) < -1e-10:
                raise ArithmeticError("uncausal projected self energy")
            data[name] = g
            diagnostic[f"{mode}_{depth}_{name}"] = dict(
                trace_eV=np.trace(g, axis1=1, axis2=2).tolist(),
                min_width=float(np.linalg.eigvalsh(g[1])[0]),
                core_eV=core[:, 0].tolist(),
                first_eV=g[:, 0, 0].tolist(),
                asymmetry=err,
                offdiag_eV=[np.max(abs(u - np.diag(u.diagonal()))) for u in g],
                sha256=hashlib.sha256(
                    np.ascontiguousarray(g, dtype="<f8").tobytes()
                ).hexdigest(),
            )
        output[mode, depth] = data
    info.update(
        matrices=diagnostic,
        radial_s=time.perf_counter() - zero,
        trace_by_wave_eV=[[*k, v] for k, v in traces.items()],
    )
    return output, info


def solve(hole, state, ws):
    start = time.perf_counter()
    r, groups = residual(state, ws, hole)
    ionic = time.perf_counter()
    plan, kappas = plans(state, groups)
    angular = time.perf_counter()
    print(hole, ws["ns"], "plan", len(plan), kappas, angular - start, flush=True)
    info = dict(
        ionic_s=ionic - start,
        angular_s=angular - ionic,
        thresholds=threshold_checks(state, groups),
    )
    data = {}
    for dense, grid in ((False, "native"), (True, "refined")):
        t = time.perf_counter()
        m = mesh(r, next(iter(state["blocks"].values())), dense, kappas, hole)
        data[grid], info[grid] = contract(state, groups, plan, m)
        info[grid]["s"] = time.perf_counter() - t
    info.update(
        total_s=time.perf_counter() - start,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return data, info


def corrected(states, depth, parts, *, remove_interference=False):
    """Replace K and optionally all radiating lower levels in one operation."""
    new = dict(states)
    poles = states["neutral"]["info"]["holes"]
    for h in parts:
        blocks = {}
        for label, b in states[h]["blocks"].items():
            n = b["sizes"][depth - 1]
            shift = parts[h][label][0]
            old_shift = np.array([poles[key]["shift_eV"] for key in b["labels"][:n]])
            H = b["H"].copy()
            H[:n, :n] += shift - np.diag(old_shift)
            blocks[label] = {**b, "H": H}
        new[h] = {**states[h], "blocks": blocks}
    levels = old.levels(new, depth)
    for blocks in parts.values():
        for label, (_, width) in blocks.items():
            e, v, _ = levels[label]
            g = v.T @ width @ v
            if remove_interference:
                g = np.diag(g.diagonal())
            levels[label] = (e, v, g)
    return levels


def diagnostic(level, rates):
    """K-prepared spectrum only. Lower decay operators can have a nullspace."""
    from atomx.properties.transitions.kl_satellites import density

    active, rad, total = old.widths(level, rates, "full")
    upper, v, _ = level["K1"]
    x = lt.integrated_population(upper, total["K1"], np.diag(v[0] ** 2))
    a = lt.decay(upper, total["K1"])
    curves = [
        lt.poles(a, lt.decay(level[b][0], total[b]), x, d)
        for (b, m), d in active.items()
    ]
    z, r = (np.concatenate([c[j].ravel() for c in curves]) for j in (0, 1))
    y = density(np.arange(35000, 41001) / 10, z, r)
    if not np.isfinite(y).all() or np.min(y) < 0:
        raise ArithmeticError("invalid full spectrum")
    blocks = {}
    for label in old.UPPER:
        e, v, g = level[label]
        w = total[label]
        eig = np.linalg.eigvalsh(w)
        blocks[label] = dict(
            level_eV=e.tolist(),
            radiative_eV=rad[label].diagonal().tolist(),
            nonradiative_eV=g.diagonal().tolist(),
            minimum_eV=eig[0],
            rank=int(np.linalg.matrix_rank(w)),
            auger_offdiag_eV=np.max(abs(g - np.diag(g.diagonal()))),
        )
    return dict(
        shells=blocks,
        spectrum=dict(start_eV=3500.0, step_eV=0.1, density_per_eV=y.tolist()),
    )


def evaluate(ns, s, data):
    t = time.perf_counter()
    ref = baseline()["cases"][str(ns)]
    previous_K = ref["continuum"]["native"]["terms_eV"]["valence"]
    systems = {
        f"previous_{d}": previous.replace_k(s, np.array(previous_K), d)[0]
        for d in (2, 3)
    }

    def terms(grid, model, depth, holes=HOLES):
        return {h: data[h][grid][model, depth] for h in holes}

    for grid in ("native", "refined"):
        for d in (2, 3):
            systems[f"{grid}_{d}"] = corrected(s, d, terms(grid, "all", d))
    systems["upper_only"] = corrected(s, 3, terms("refined", "all", 3, ("K",)))
    systems["no_d"] = corrected(s, 3, terms("refined", "no_d", 3))
    systems["no_cross"] = corrected(
        s, 3, terms("refined", "all", 3), remove_interference=True
    )
    c = {k: v for d in s.values() for k, v in d["blocks"].items()}
    idx = {k: lt.expand(v["signatures"]) for k, v in c.items()}
    rates = {name: {} for name in systems}
    checks = []
    for a in old.UPPER:
        for b in c:
            mats, err = old.transition(a, b, c, idx, systems, s["K"]["ws"])
            checks.extend(err.values())
            for (name, mode), d in mats.items():
                rates[name][a, b, mode] = d
    t1 = time.perf_counter()
    beta = EV * (
        sum(s["K"]["info"]["ledger_Ha"].values())
        - sum(sum(s[h]["info"]["ledger_Ha"].values()) for h in ("M2", "M3")) / 2
    )
    spectra = {}
    replay = {}
    for name, level in systems.items():
        if len(rates[name]) != 217:
            raise ArithmeticError("radiative coverage mismatch")
        row = old.spectrum(level, rates[name], "full", beta)
        if ns == 200 and name == "refined_3":
            row.update(diagnostic(level, rates[name]))
        if name.startswith("previous"):
            replay[name] = previous.shifts(
                row, ref["spectra"]["native_valence_" + name[-1]]
            )
            if not previous.changes_ok(replay[name], 1e-6, 1e-8):
                raise ArithmeticError(f"previous spectrum changed {replay}")
        spectra[name] = row
    return dict(
        spectra=spectra,
        states={k: st["info"] for k, st in s.items()},
        replay=replay,
        radial_error=max(checks),
        transitions_s=t1 - t,
        elapsed_s=time.perf_counter() - t,
        rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def threshold_checks(state, groups):
    data = {}
    for depth in (2, 3):
        bounds = {}
        thresholds = {}
        for name, b in state["blocks"].items():
            n = b["sizes"][depth - 1]
            values = np.linalg.eigvalsh(b["H"][:n, :n]) / EV
            bounds[name] = [values[0], values[-1]]
        lo, hi = min(x[0] for x in bounds.values()), max(x[1] for x in bounds.values())
        changes = []
        for key, (_sig, systems) in groups.items():
            name = "_".join(map(str, key))
            t, v = systems[depth]
            thresholds[name] = t.tolist()
            changes.extend([name, float(e)] for e in t if (e + lo <= 0 < e + hi))
        data[str(depth)] = dict(
            kinetic_Ha=thresholds,
            initial_bounds_Ha=bounds,
            possible_crossings_Ha=changes,
        )
    return data


def validation(cases, ref):
    lines = ref["kl_reference"]["lines"]
    obs = ref["observations"]
    direct = {key: d["direct_eV"] for key, d in lines.items()}
    theory = old.sat.line_score({k: v["theory_eV"] for k, v in lines.items()}, direct)
    checks = {}
    scores = {}
    changes = {}
    for n, c in cases.items():
        spectra = c["spectra"]
        scores[n] = {}
        for tag, row in spectra.items():
            entry = old.sat.line_score(row["predicted_peaks_eV"], direct)
            vals = previous.indicators(row)
            entry["errors_eV"].update(
                KM23=vals["KM23"] - obs["km"]["direct_eV"],
                width2=vals["width2"] - obs["cf"]["KL2"][0],
                width3=vals["width3"] - obs["cf"]["KL3"][0],
            )
            entry["width_difference_eV"] = vals["width3"] - vals["width2"]
            entry["fluorescence_error"] = vals["fluorescence"] - obs["fluor"]["value"]
            scores[n][tag] = entry
        first = scores[n]["refined_3"]
        errors = first["errors_eV"]
        prior = scores[n]["previous_3"]["errors_eV"]
        checks[n] = dict(
            alpha=all(
                abs(errors[k]) < abs(row[k])
                for k in ("KL2", "KL3", "splitting")
                for row in (prior, theory["errors_eV"])
            ),
            beta=abs(errors["KM23"]) <= abs(prior["KM23"]),
            widths=all(
                abs(errors["width" + i]) <= obs["cf"]["KL" + i][1] for i in ("2", "3")
            ),
            fluorescence=abs(first["fluorescence_error"])
            <= obs["fluor"]["uncertainty"],
        )
        for a, b in (
            ("native_2", "native_3"),
            ("refined_2", "refined_3"),
            ("native_2", "refined_2"),
            ("native_3", "refined_3"),
        ):
            changes[f"{n}_{a}_{b}"] = previous.shifts(spectra[a], spectra[b])
    for name in ("native_2", "native_3", "refined_2", "refined_3"):
        changes[name] = previous.shifts(
            cases["160"]["spectra"][name], cases["200"]["spectra"][name]
        )
    return dict(
        scores=scores,
        NIST=theory,
        checks=checks,
        changes=changes,
        numerical=all(previous.changes_ok(r, 0.01, 0.001) for r in changes.values()),
    )


def sources():
    from atomx.numerics.bspline import basis
    from atomx.potentials import nuclear

    root = old.sat.ca.xes.ROOT
    paths = [Path(__file__).resolve(), Path(previous.__file__).with_suffix(".json")]
    paths.extend(
        Path(m.__file__).resolve()
        for m in (decay, basis, nuclear, shell_exchange, auger_exchange)
    )
    return previous.sources() | {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def run():
    import scipy

    start = time.perf_counter()
    cpu0 = sum(os.times()[:4])
    load = os.getloadavg()[0]
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise RuntimeError("require single numerical threads")
    old_hash = sources()
    ref = baseline()
    grids = (160, 200)
    with ProcessPoolExecutor(4) as pool:
        jobs = {
            (n, h): pool.submit(old.build, n, h)
            for h in ("K", "M3", "L3", "M1", "N1", "M2", "L1", "L2", "neutral")
            for n in grids
        }
        states = {
            n: {h: jobs[n, h].result() for h in (*old.LABELS, "neutral")} for n in grids
        }
    for n, ss in states.items():
        for h, state in ss.items():
            if any(
                state["info"][k] != ref["cases"][str(n)]["states"][h][k]
                for k in ("spinor_sha256", "grid_sha256", "occupation")
            ):
                raise ValueError("state identity drift")
    scf_s = time.perf_counter() - start
    print("SCF", scf_s, flush=True)
    output = {n: {} for n in grids}
    stage_rss = [
        4 * max(d["info"]["peak_KiB"] for st in states.values() for d in st.values())
    ]
    for workers, holes in ((4, ("L3", "L2", "K", "L1", "M3", "M2")), (2, ("M1",))):
        with ProcessPoolExecutor(workers) as pool:
            jobs = {
                (n, h): pool.submit(solve, h, states[n][h], states[n]["K"]["ws"])
                for h in holes
                for n in (200, 160)
            }
            for (n, h), job in jobs.items():
                output[n][h] = job.result()
        stage_rss.append(workers * max(output[n][h][1]["rss_KiB"] for n, h in jobs))
    print("nonradiative", time.perf_counter() - start - scf_s, flush=True)
    poles_s = time.perf_counter() - start - scf_s
    with ProcessPoolExecutor(2) as pool:
        jobs = {
            n: pool.submit(
                evaluate, n, states[n], {h: v[0] for h, v in output[n].items()}
            )
            for n in grids
        }
        cases = {str(n): j.result() for n, j in jobs.items()}
    for n in grids:
        cases[str(n)]["channels"] = {h: v[1] for h, v in output[n].items()}
    report = validation(cases, ref)
    if sources() != old_hash:
        raise RuntimeError("source drift")
    worker = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    master = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stage_rss.append(2 * max(d["rss_KiB"] for d in cases.values()))
    timing = dict(
        wall_s=time.perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - cpu0,
        stages_s=dict(old_states=scf_s, nonradiative=poles_s),
        peak_worker_KiB=worker,
        peak_parent_KiB=master,
        stage_workers_KiB=stage_rss,
        rss_upper_MiB=(max(stage_rss) + master) / 1024,
        load1=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )
    return dict(
        sources=old_hash,
        observations=ref["observations"],
        kl_reference=ref["kl_reference"],
        cases=cases,
        report=report,
        timing=timing,
        numpy=np.__version__,
        scipy=scipy.__version__,
        HARTREE_EV=EV,
    )


if __name__ == "__main__":
    result = run()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, default=old._scalar, allow_nan=False, indent=1) + "\n"
    )
    print(result["timing"])
