"""Finite-field and stationary derivative audit for KL radiative feedback."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from pathlib import Path

import numpy as np

from atomx.constants import ALPHA, BOHR_RADIUS_FM, C_SQ, HARTREE_EV
from atomx.properties.transitions import kl_mixed as mix
from docs.nist_next import hold, run
from docs.nist_p0 import compare
from docs.nist_response import field
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
NAMES = ("Xe", "Ba", "Cd")
NS = (120, 160)
HOLES = run.breit.HOLES
STEP = 1 / 8
POINTS = (
    (0, 0, "Q"),
    (1, 0, "Q"),
    *mix.field_points(STEP),
    *mix.field_points(STEP / 2),
)


def worker_sources():
    paths = [
        Path(mix.__file__).resolve(),
        Path(field.__file__).resolve(),
        field.HERE / "field.json",
    ]
    sources = field.worker_sources()
    del sources["worker_sha256"]
    sources.update({str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths})
    worker = Path(__file__).read_bytes().split(b"\n# Controls", 1)[0].rstrip()
    return sources, hashlib.sha256(worker).hexdigest()


def calculate(name, hole, ns):
    start = time.perf_counter()
    r, ref = run.kl.vacancy(*run.ALL[name], hole, ns)
    csf = run.breit.csf_for(r.subshells, hole)
    ref.update(
        J2=csf.total_J2,
        parity=csf.parity,
        spinor_sha256=run.breit.spinor_hash(r.orbitals_by_subshell()),
    )
    scf = time.perf_counter()
    model = mix.MixedResponse(r, hole)
    begin = time.perf_counter()
    points = []
    for b, t, a in POINTS:
        x, row = model.stationary(b, t, a)
        raw = {
            (s.n, s.kappa): (*u, s.occupation)
            for u, s in zip(x, r.subshells, strict=True)
        }
        row["spinor_sha256"] = run.breit.spinor_hash(raw)
        if t == 0:
            row["direct_Ha"] = model.trace(x)
            row["projected_Ha"] = {k: model.action(x, k)[0] for k in ("S", "Q")}
            model.check(row["direct_Ha"], row["projected_Ha"])
        points.append(row)
        if (b, t) == (1, 0):
            primary = time.perf_counter()
    model.magnetic.dc.cache.release_shared_banks()
    return dict(
        reference=ref,
        points=points,
        scf_s=scf - start,
        setup_s=begin - scf,
        endpoints_s=primary - begin,
        controls_s=time.perf_counter() - primary,
    )


def worker(task):
    name, hole, ns = task
    start = time.perf_counter()
    cpu = time.process_time()
    try:
        d = calculate(*task)
    except Exception as error:
        d = dict(failure=repr(error))
    d.update(
        name=name,
        hole=hole,
        ns=ns,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    print(
        task, d.get("failure", "OK"), d["wall_s"], d["cpu_s"], d["peak_MiB"], flush=True
    )
    return d


def compute(path, workers):
    before = time.perf_counter()
    sources, worker_hash = worker_sources()
    tasks = [(n, h, ns) for n in NAMES for ns in NS for h in HOLES]
    data = dict(
        sources=sources,
        worker_sha256=worker_hash,
        workers=workers,
        states=[],
        load_before=os.getloadavg(),
    )
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(worker, tasks):
            data["states"].append(row)
            hold.save(path, data)
    if worker_sources() != (sources, worker_hash):
        raise ValueError("worker drift")
    data.update(
        wall_s=time.perf_counter() - before,
        load_after=os.getloadavg(),
        parent_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    hold.save(path, data)
    return data


# Controls and scoring. The parallel worker does not consume reference lines.
ION_SOURCE = "https://arxiv.org/pdf/physics/0411247"
# Table I, column order rms (fm), F(2s), F(2p3/2), uncertainty for both F.
ION = {
    40: (4.270, -0.3968, -0.1353, 0.0002),
    50: (4.655, -0.3693, -0.1288, 0.0002),
    60: (4.914, -0.3590, -0.1261, 0.0002),
}


def channel(ws, z, radius, kappa):
    """One-electron no-pair space and an SE perturbation in that space."""
    from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices, solve_dirac

    n = ws["ns"]
    h, s = build_dirac_matrices(n, kappa, z, ws, lambda r: -z / max(r, radius))
    res = solve_dirac(h, s, n, kappa, refine_rydberg=False)
    mask = res.eigenvalues > -C_SQ
    e = res.eigenvalues[mask]
    c = res.coefficients[:, mask]
    gram = np.max(abs(c.T @ s @ c - np.eye(len(e))))
    if not (
        n // 2 < len(e) < n
        and gram < 1e-7
        and e[0] < e[1] < 0
        and np.all(np.diff(e) > 0)
    ):
        raise ValueError("invalid ionic branch")
    a = c.T @ mix.self_energy_matrix(ws, z, kappa) @ c
    if not np.max(abs(a - a.T)) < 1e-10:
        raise ArithmeticError("asymmetric projected self energy")
    return e, c, a, gram


def ion_orbital(block, i):
    """Respond one root to S, including all other same-kappa positive roots."""
    e, c, s, gram = block
    mask = np.arange(len(e)) != i
    dc = c[:, mask] @ (s[mask, i] / (e[i] - e[mask]))
    x = c[:, i]
    perturbed = {}
    residual = 0.0
    retained = 1.0
    for step in (-STEP, -STEP / 2, STEP / 2, STEP):
        h = np.diag(e) + step * s
        values, u = np.linalg.eigh(h)
        v = u[:, i]
        residual = max(residual, np.linalg.norm(h @ v - values[i] * v))
        retained = min(retained, v[i] ** 2)
        perturbed[step] = (c @ v * np.sign(v[i])).reshape(2, -1)
    if not (residual < 1e-6 and retained >= 0.99):
        raise ArithmeticError("lost ionic root")
    return (
        x.reshape(2, -1),
        dc.reshape(2, -1),
        perturbed,
        dict(
            gram=gram,
            dimension=len(e),
            energy_Ha=e[i],
            residual_Ha=residual,
            retained=retained,
        ),
    )


def ion_pair(core, valence, kappa, cache, z):
    """Differentiate the core-valence pair energy, excluding core self-pairs."""
    from atomx.numerics.bspline import convol
    from atomx.properties.transitions import kl_magnetic as mag

    c, dc, pc, core_log = core
    v, dv, pv, val_log = valence
    ws = cache.bsp_data
    (k,) = mag.mbpt._allowed_k_range(-1, kappa)
    angular = mag.exchange_lambda(-1, kappa, k) / (4 * abs(kappa))

    def potential(a, b, rank, u):
        return np.einsum("cab,cb->ca", mag.rpa._hole_potential(a, b, cache, rank), u)

    # q_c q_v = 2. The full 1s shell gives the same pair trace for any m_v.
    direct = 4 * np.array(
        [np.vdot(dc, potential(v, v, 0, c)), np.vdot(dv, potential(c, c, 0, v))]
    )
    exchange = (
        -4
        * angular
        * np.array(
            [np.vdot(dc, potential(c, v, k, v)), np.vdot(dv, potential(c, v, k, c))]
        )
    )
    # Two singly occupied shells suppress all same-shell terms in this pair.
    _, g = mag._Breit(ws, [-1, kappa], [1, 1]).evaluate(np.stack([c, v]))
    breit = 2 * np.array([np.vdot(g[0], dc), np.vdot(g[1], dv)])
    scale = (z * ALPHA) ** 3
    parts = np.stack([direct, exchange, breit]) / scale
    samples = []
    for t in pc:
        a, b = pc[t], pv[t]
        f = convol.compute_slater_fk_cell(*a, *b, ws, 0, cache)
        ex = convol.compute_slater_gk_cell(*a, *b, ws, k, cache)
        m = mag.db.compute_dbsr_breit_energy(
            [(*a, 1, -1, "core"), (*b, 1, kappa, "valence")], ws
        )
        samples.append(dict(t=t, pair_Ha=[2 * f, -2 * angular * ex, 2 * m]))
    return dict(
        core=core_log,
        valence=val_log,
        channel=kappa,
        analytic_F=parts.tolist(),
        fields=samples,
    )


def ion(z, ns):
    from atomx.numerics.bspline.basis import prepare_bspline_data
    from atomx.numerics.bspline.convol import ConvolCache
    from atomx.numerics.bspline.knots import make_knots

    radius = ION[z][0] / BOHR_RADIUS_FM
    knots = make_knots(ns, 11, radius / 16, 75.0)
    knots[np.argmin(abs(knots - radius))] = radius
    ws = prepare_bspline_data(knots, ns, 11)
    cache = ConvolCache(ws)
    s = channel(ws, z, radius, -1)
    p = channel(ws, z, radius, -2)
    core = ion_orbital(s, 0)
    out = {
        "2s": ion_pair(core, ion_orbital(s, 1), -1, cache, z),
        "2p3/2": ion_pair(core, ion_orbital(p, 0), -2, cache, z),
    }
    cache.release_shared_banks()
    return out


def ion_score(rows):
    if set(rows) != set(map(str, ION)):
        raise ValueError("missing ion")
    result = {}
    for z, (r, s, p, u) in ION.items():
        for name, k, target in (("2s", -1, s), ("2p3/2", -2, p)):
            grids = {}
            for ns in NS:
                row = rows[str(z)][str(ns)][name]
                if row["channel"] != k or not all(
                    d["gram"] < 1e-7
                    and d["retained"] >= 0.99
                    and d["residual_Ha"] < 1e-6
                    and ns // 2 < d["dimension"] < ns
                    and d["energy_Ha"] < 0
                    for d in (row["core"], row["valence"])
                ):
                    raise ValueError("invalid ionic state")
                v = {point["t"]: np.array(point["pair_Ha"]) for point in row["fields"]}
                if (
                    set(v) != {-STEP, STEP, -STEP / 2, STEP / 2}
                    or len(row["fields"]) != 4
                ):
                    raise ValueError("wrong ionic stencil")

                def differentiate(h, values=v, scale=(z * ALPHA) ** 3):
                    return (values[h] - values[-h]) / (2 * h * scale)

                fd = (4 * differentiate(STEP / 2) - differentiate(STEP)) / 3
                parts = np.array(row["analytic_F"])
                if (
                    parts.shape != (3, 2)
                    or not np.max(abs(fd - parts.sum(axis=1))) < 1e-5
                ):
                    raise ArithmeticError("ionic field check failed")
                grids[ns] = dict(
                    F=parts.sum(),
                    coulomb_F=parts[:2].sum(),
                    breit_F=parts[2].sum(),
                    core_F=parts[:, 0].sum(),
                    valence_F=parts[:, 1].sum(),
                    max_fd_error_F=np.max(abs(fd - parts.sum(axis=1))),
                )
            main = grids[120]
            drift = grids[160]["F"] - main["F"]
            if not abs(drift) < 1e-4:
                raise ArithmeticError("unconverged ion")
            result[f"{z}-{name}"] = dict(
                **main,
                rms_fm=r,
                target_F=target,
                unc_F=u,
                grid_change_F=drift,
                error_F=main["F"] - target,
                error_eV=(main["F"] - target) * (z * ALPHA) ** 3 * HARTREE_EV,
                within=bool(abs(main["F"] - target) <= u),
            )
    return result


def stencil(points, h):
    """Evaluate signed central differences before extrapolation."""

    def diff(fn):
        return (fn(h) - fn(-h)) / (2 * h)

    return dict(
        SE_energy=diff(lambda b: diff(lambda t: points[b, t, "S"]["reduced_Ha"])),
        SE_b=diff(lambda b: points[b, 0, "S"]["insertion_Ha"]),
        B_se=diff(lambda t: points[0, t, "S"]["breit_Ha"]),
        Q_b=diff(lambda b: sum(points[b, 0, "S"]["direct_Ha"].values())),
        B_q=diff(lambda t: points[0, t, "Q"]["breit_Ha"]),
        Q0=diff(lambda t: points[0, t, "Q"]["reduced_Ha"]),
        Q1=diff(lambda t: points[1, t, "Q"]["reduced_Ha"]),
    )


def differentiate(points):
    """Check Maxwell symmetry at the origin and stationary endpoints."""
    a = stencil(points, STEP)
    b = stencil(points, STEP / 2)
    f = {k: (4 * b[k] - a[k]) / 3 for k in b}
    checks = {
        "half_step": max(abs(b[k] - f[k]) for k in b),
        "SE_mixed": np.ptp([f["SE_energy"], f["SE_b"], f["B_se"]]),
        "Q_mixed": abs(f["Q_b"] - f["B_q"]),
        "Q0": abs(f["Q0"]),
    }
    diff = {
        k: points[1, 0, "Q"]["direct_Ha"][k] - v
        for k, v in points[0, 0, "Q"]["direct_Ha"].items()
    }
    q = sum(diff.values())
    checks["Q1"] = abs(f["Q1"] - q)
    checks["endpoint_delta"] = abs(f["Q1"] - f["Q0"] - q)
    if not all(
        0 <= v < (1e-6 if k == "half_step" else 1e-7) for k, v in checks.items()
    ):
        raise ArithmeticError(f"failed mixed derivative or step gate {checks}")
    return dict(
        static=points[1, 0, "Q"]["reduced_Ha"],
        **diff,
        radiative=q,
        SE_leading=f["SE_energy"],
        Q_leading=f["Q_b"],
        beyond_leading=q - f["Q_b"],
        Q_finite=f["Q1"] - f["Q0"],
    ), checks


def check_vacancy(row, previous, magnetic):
    n, h, ns = row["name"], row["hole"], row["ns"]
    if "failure" in row:
        raise ArithmeticError(f"{n} {h} {ns} failed: {row['failure']}")
    d = row["reference"]
    hold.state(d, run.ALL[n][1])
    if not (
        (d["J2"], d["parity"]) == HOLES[h]
        and all(
            d[k] == previous[k]
            for k in ("J2", "parity", "spinor_sha256", "occupation", "nucleus")
        )
        and 0 <= d["max_same_kappa_overlap"] <= 1e-7
        and set(d["terms_Ha"]) == {"DF", "Breit", "VP"}
        and all(
            abs(d["terms_Ha"][k] - previous["terms_Ha"][k]) < 1e-9
            for k in d["terms_Ha"]
        )
        and all(abs(d[k] - previous[k]) < 1e-9 for k in ("wk_Ha", "shabaev_Ha"))
    ):
        raise ValueError("vacancy or Coulomb reference drift")
    points = {(p["b"], p["t"], p["operator"]): p for p in row["points"]}
    if set(points) != set(POINTS) or len(row["points"]) != len(POINTS):
        raise ValueError("wrong signed field grid")
    zero = points[0, 0, "Q"]
    full = points[1, 0, "Q"]
    ref = {"se": d["shabaev_Ha"], "vp": d["terms_Ha"]["VP"], "wk": d["wk_Ha"]}
    if (
        # The identity Cayley product can replace signed -0.0 padding by
        # +0.0. The untouched DF bytes above are checked against the archive.
        zero["angle_norm"] != 0
        or zero["iterations"] != 1
        or len(set(v["spinor_sha256"] for v in points.values())) != len(points)
        or not abs(zero["minimum_retained"] - 1) < 1e-12
        or not abs(zero["dc_Ha"] - d["terms_Ha"]["DF"]) < 1e-8
        or not abs(zero["breit_Ha"] - d["terms_Ha"]["Breit"]) < 1e-9
        or not all(abs(zero["direct_Ha"][k] - v) < 1e-9 for k, v in ref.items())
    ):
        raise ValueError("field origin drift")
    if magnetic:
        end = magnetic["endpoint"]
        if (
            end["spinor_sha256"] != full["spinor_sha256"]
            or not abs(full["reduced_Ha"] - magnetic["trials"]["full"]["response_Ha"])
            < 1e-9
            or not all(
                abs(
                    full["direct_Ha"][k]
                    - end["frozen_terms_Ha"]["shabaev" if k == "se" else k]
                )
                < 1e-9
                for k in ref
            )
        ):
            raise ValueError("inconsistent archived magnetic endpoint")
    z, _, cfg = run.ALL[n]
    shells = run.kl.ke._parent(z, cfg)
    hole_k = next(s.kappa for s in shells if s.label == run.kl.LABELS[h])
    count = sum(s.kappa == hole_k for s in shells) - 1
    gaps = []
    for (b, t, op), v in points.items():
        reduced = (
            v["dc_Ha"]
            - d["terms_Ha"]["DF"]
            + b * (v["breit_Ha"] - d["terms_Ha"]["Breit"])
            + t * (v["insertion_Ha"] - (ref["se"] if op == "S" else sum(ref.values())))
        )
        if not (
            0 <= v["gradient_Ha"] < 1e-6
            and 0 <= v["gram"] < 1e-7
            and 0.99 <= v["minimum_retained"] <= 1.0 + 1e-7
            and 0 <= v["angle_norm"] <= 0.1
            and 1 <= v["iterations"] <= 80
            and v["dimension"] == zero["dimension"]
            and v["occupied_rotations"] == count
            and 0 < v["occupied_rotations"] < v["dimension"]
            and abs(v["reduced_Ha"] - reduced) < 1e-9
            and len(v["spinor_sha256"]) == 64
            and set(v["spinor_sha256"]) <= set("0123456789abcdef")
        ):
            raise ValueError("nonstationary or mismatched signed field")
        if t == 0:
            direct = v["direct_Ha"]
            projected = v["projected_Ha"]
            if (
                set(direct) != set(ref)
                or set(projected) != {"Q", "S"}
                or v["insertion_Ha"] != projected[op]
            ):
                raise ValueError("inconsistent insertion")
            mix.MixedResponse.check(direct, projected)
            gaps.extend(
                [
                    abs(direct["se"] - projected["S"]),
                    abs(sum(direct.values()) - projected["Q"]),
                ]
            )
    values, checks = differentiate(points)
    checks["operator"] = max(gaps)
    return values, checks


def panel(energies, direct, refs, names, numerical):
    target = {n: direct[n] for n in names}
    errors = {}
    metrics = {}
    for k, v in energies.items():
        errors[k], metrics[k] = compare.score(v, target)
    wins = {
        k: numerical
        and all(metrics["mixed"][g] < metrics[k][g] for g in compare.old.GATES)
        for k in ("original", "static", "NIST")
    }
    return dict(
        errors_eV=errors,
        metrics=metrics,
        beats_all_three=wins,
        halved=bool(metrics["mixed"]["mae_eV"] <= metrics["original"]["mae_eV"] / 2),
        paired_mae_range_eV={
            k: compare.sensitivity(
                dict(unclipped=errors["mixed"], NIST=errors[k]), refs
            )["independent_direct_range_eV"]
            for k in wins
        }
        if len(names) > 1
        else {},
    )


def summarize(data):
    sources, digest = worker_sources()
    # The recorded run predates import sorting. Pin both byte sequences.
    # This pair differs only by moving HARTREE_EV to the end of the
    # atomx.constants import. No other digest transition is accepted.
    import_sort = (data["worker_sha256"], digest) == (
        "2dc9dfb9c65d4751917781a4c42edb7bad705a8735b17baf71a2398c03d8eb68",
        "3efcc406e20c9700c8bde31aa2d9dc7d68a24fb10332e633f5326f89900148ad",
    )
    if data["sources"] != sources or (
        data["worker_sha256"] != digest and not import_sort
    ):
        raise ValueError("stale calculation sources")
    rows = {(r["name"], r["hole"], r["ns"]): r for r in data["states"]}
    if set(rows) != {(n, h, ns) for n in NAMES for ns in NS for h in HOLES} or len(
        rows
    ) != len(data["states"]):
        raise ValueError("ambiguous or incomplete panel")
    if not (
        1 <= data["workers"] <= 4
        and 0 < data["parent_peak_MiB"] < 2048
        and all(
            0 < r["wall_s"] <= data["wall_s"] < np.inf
            and 0 < r["cpu_s"] < np.inf
            and 0 < r["peak_MiB"] < 2048
            for r in rows.values()
        )
    ):
        raise ValueError("invalid measured costs")
    old = compare.read(hold.HERE / "hold.json")
    frozen = hold.replay(old)
    prev = compare.read(field.HERE / "field.json")
    field.replay(prev)
    magnetic = {(r["name"], r["hole"], r["ns"]): r for r in prev["states"]}
    refs = compare.read(hold.HERE / "nist.json")
    direct = {n: frozen["panels"]["combined"]["direct_eV"][n] for n in NAMES}
    energies = {k: {} for k in ("original", "static", "mixed", "NIST")}
    shifts = {}
    changes = {}
    errors = []
    for n in NAMES:
        by_grid = shifts[n] = {}
        for ns in NS:
            states = {}
            for h in HOLES:
                states[h], e = check_vacancy(
                    rows[n, h, ns],
                    old["cases"][n][f"h{ns}"][h],
                    magnetic.get((n, h, ns)),
                )
                errors.append(e)
            by_grid[str(ns)] = {
                k: field.emission({h: v[k] for h, v in states.items()})
                for k in states["K"]
            }
        a, b = by_grid["120"], by_grid["160"]
        previous = frozen["predictions"][n]
        energies["original"][n] = previous["unclipped"]
        energies["static"][n] = compare.combine(energies["original"][n], a["static"])
        energies["mixed"][n] = compare.combine(energies["static"][n], a["radiative"])
        energies["NIST"][n] = compare.old.doublet(
            *(refs[n]["lines"][k]["theory_eV"] for k in xes.LINES)
        )
        drift = changes[n] = {
            k: compare.combine(b[k], a[k], -1)
            for k in ("static", "radiative", "SE_leading", "Q_leading")
        }
        drift["total"] = compare.combine(
            previous["changes_eV"]["hole"],
            compare.combine(drift["static"], drift["radiative"]),
        )
    num = frozen["numerical_pass"] and all(
        abs(v) < 0.01 for d in changes.values() for p in d.values() for v in p.values()
    )
    panels = {
        group: panel(energies, direct, refs, names, num)
        for group, names in (
            ("previous", NAMES[:2]),
            ("transfer", NAMES[2:]),
            ("all", NAMES),
        )
    }
    return dict(
        import_sort_after_run=import_sort,
        current_worker_sha256=digest,
        direct_eV=direct,
        energies_eV=energies,
        panels=panels,
        increments_eV=shifts,
        grid_eV=changes,
        numerical_pass=num,
        max_errors_Ha={k: max(err[k] for err in errors) for k in errors[0]},
        worker_sum_s={
            k: sum(row[k] for row in rows.values())
            for k in (
                "scf_s",
                "setup_s",
                "endpoints_s",
                "controls_s",
                "wall_s",
                "cpu_s",
            )
        },
        rss_bound_MiB=data["workers"] * max(r["peak_MiB"] for r in rows.values())
        + data["parent_peak_MiB"],
    )


def anchors():
    from atomx.numerics.bspline import basis, knots

    paths = [Path(x.__file__).resolve() for x in (basis, knots)]
    return dict(
        article=ION_SOURCE,
        table="I",
        rms_and_F={str(z): list(r) for z, r in ION.items()},
        sources={str(p.relative_to(xes.ROOT)): xes.digest(p) for p in paths},
    )


def audit_ions():
    start = time.perf_counter()
    cpu = time.process_time()
    raw = {str(z): {str(ns): ion(z, ns) for ns in NS} for z in ION}
    return dict(
        references=anchors(),
        cases=raw,
        score=ion_score(raw),
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def replay(data):
    if data["script_sha256"] != xes.digest(Path(__file__)):
        raise ValueError("stale mixed analysis")
    a = data["ions"]
    if a["references"] != anchors() or a["score"] != ion_score(a["cases"]):
        raise ValueError("ionic reference drift")
    report = summarize(data)
    if data["report"] != report:
        raise ValueError("mixed report drift")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--compute", type=Path)
    mode.add_argument("--collect", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    ap.add_argument("--output", type=Path, default=HERE / "mixed.json")
    args = ap.parse_args()
    if args.compute or args.collect:
        data = (
            compute(args.compute, args.workers)
            if args.compute
            else compare.read(args.collect)
        )
        data.update(
            report=summarize(data),
            ions=audit_ions(),
            script_sha256=xes.digest(Path(__file__)),
        )
        hold.save(args.output, data)
    archived = compare.read(args.output)
    report = replay(archived)
    print(
        json.dumps(
            dict(
                all=report["panels"]["all"],
                max_errors_Ha=report["max_errors_Ha"],
                numerical_pass=report["numerical_pass"],
                ions=archived["ions"]["score"],
            ),
            indent=2,
        )
    )
