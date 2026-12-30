"""Frozen isolated-Cu no-shake diagnostic, separate from the crystal predictor."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from atomx.methods import dirac_fock as df
from atomx.numerics import radial_workspace as rw
from atomx.numerics.bspline import evaluate
from scripts import excited_cu_score as foil

HERE = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/sudden"
SHELLS = {-1: (1, 2, 3), 1: (2, 3), -2: (2, 3), 2: (3,), -3: (3,)}


def state(ns, core, valence):
    config = f"1s{core} 2s2 2p6 3s2 3p6 3d10" + (" 4s1" if valence else "")
    solver = df.DFSolver.from_configuration(
        29,
        config,
        ns=ns,
        ks=7,
        r_max=50,
        nuclear="point",
        exchange="hf",
        core_hole_stationary=True,
    )
    a = solver.solve(tol=1e-8, max_iter=300, mode="orbital", orbital_tolerance=1e-7)
    diag = a.solver_diagnostics
    occ = {(n, k): 2 * abs(k) for k, nn in SHELLS.items() for n in nn}
    occ[1, -1] = core
    if valence:
        occ[4, -1] = 1
    if {k: v[2] for k, v in a.orbitals_by_subshell().items()} != occ:
        raise ArithmeticError("configuration changed")
    record = dict(
        config=config,
        n=sum(occ.values()),
        energy_Ha=a.total_energy,
        ns=ns,
        iterations=a.iterations,
        converged=bool(a.converged),
        residual=a.residual,
        proposal=diag["undamped_orbital_update_norm"],
        applied=diag["applied_orbital_update_norm"],
        nucleus=diag["_nuclear_profile"],
        rotation=diag["_core_hole_rotation_mode"],
    )
    print(record, flush=True)
    if not (
        a.converged
        and a.residual <= 1e-8
        and record["proposal"] <= 1e-7
        and record["applied"] <= 1e-7
        and record["nucleus"]["model"] == "point"
        and record["rotation"] == "local_stationary_v1"
    ):
        raise ArithmeticError("DF gate failed")
    return a, record


def matrices(left, right, valence):
    """Return final-bra radial overlaps for each kappa in a shared basis."""
    bd = left._bsp_data
    other = right._bsp_data
    for key in ("tp", "t", "gr", "grw", "bsp_p", "bsp_q"):
        np.testing.assert_array_equal(bd[key], other[key])
    # Independent sampling using SciPy BSpline and higher quadrature on each cell.
    t = np.unique(bd["t"])
    x, w = np.polynomial.legendre.leggauss(15)
    radii = ((t[1:] + t[:-1])[:, None] + np.diff(t)[:, None] * x).ravel() / 2
    weights = (np.diff(t)[:, None] * w).ravel() / 2
    tables, delta, orth = {}, 0.0, 0.0
    for k, nn in SHELLS.items():
        if k == -1 and valence:
            nn = (*nn, 4)
        samples = []
        for a in (left, right):
            native, independent = [], []
            waves = a.orbitals_by_subshell()
            for n in nn:
                p, q, _ = waves[n, k]
                pv, qv = rw.eval_orbital_pair(p, q, bd)
                native.append(np.r_[pv.ravel(), qv.ravel()])
                independent.append(
                    np.r_[evaluate.eval_P(p, bd, radii), evaluate.eval_Q(q, bd, radii)]
                )
            u = np.array(native) * np.sqrt(np.tile(bd["grw"].ravel(), 2))
            v = np.array(independent) * np.sqrt(np.tile(weights, 2))
            orth = max(orth, np.max(abs(u @ u.T - np.eye(len(nn)))))
            samples.append((u, v))
        (u, v), (f, g) = samples
        m = f @ u.T
        delta = max(delta, np.max(abs(m - g @ v.T)))
        tables[str(k)] = m.tolist()
    if not orth <= 1e-9 or not delta <= 1e-10:
        raise ArithmeticError(("radial metric mismatch", orth, delta))
    return dict(blocks=tables, orthogonality=orth, radial_crosscheck=delta)


def atomic(output):
    for valence, ns in product((True, False), (100, 140)):
        initial, g = state(ns, 2, valence)
        final, f = state(ns, 1, valence)
        item = dict(
            initial=g, final=f, valence=valence, **matrices(initial, final, valence)
        )
        label = "neutral" if valence else "ion"
        (output / f"{label}_{ns}.json").write_text(
            json.dumps(item, indent=2, allow_nan=False) + "\n"
        )


def project(tables, valence):
    """Unpolarized probability, summing over all 1s and 4s final substates.

    tables[kappa] contains the radial overlaps (final bra, initial ket).
    Shells ascend in n within kappa. M denotes the *surviving* 1s electron.
    """
    from scipy.linalg import block_diag

    if tables.keys() != SHELLS.keys() or type(valence) is not bool:
        raise ValueError("expected complete Cu shells and boolean 4s occupation")
    blocks = {k: np.asarray(tables[k]) for k in SHELLS}
    sectors = []
    for k, m in blocks.items():
        n = len(SHELLS[k]) + int(k == -1 and valence)
        if m.shape != (n, n) or not np.isfinite(m).all():
            raise ValueError("missing or invalid radial overlap")
        if np.linalg.svd(m, compute_uv=False)[0] > 1 + 1e-9:
            raise ValueError("overlap is not contractive")
        sectors.append(np.kron(m, np.eye(2 * abs(k))))
    full = block_diag(*sectors)
    # The first two columns represent 1s m=-1/2,+1/2. Columns 6,7 are 4s.
    basis = []
    for core_m in (0, 1):
        for val_m in range(1 + int(valence)):
            keep = np.ones(len(full), dtype=bool)
            keep[1 - core_m] = False
            if valence:
                keep[7 - val_m] = False
            basis.append(np.flatnonzero(keep))
    prob = np.array(
        [[abs(np.linalg.det(full[np.ix_(i, j)])) ** 2 for j in basis] for i in basis]
    )
    total = float(prob.sum() / len(basis))

    # Independent m-sector decomposition with singular values of small minors.
    def sqdet(m):
        return float(np.prod(np.linalg.svd(m, compute_uv=False)) ** 2)

    s = blocks[-1]
    core = [1, 2]
    a = [0, *core]
    weights = {str(k): sqdet(m) ** (2 * abs(k)) for k, m in blocks.items() if k != -1}
    closed = float(np.prod(list(weights.values())))
    para = sqdet(s) * sqdet(s[np.ix_(core, core)])
    if valence:
        b = [*core, 3]
        opposite = sqdet(s[np.ix_(a, a)]) * sqdet(s[np.ix_(b, b)])
        flip = sqdet(s[np.ix_(a, b)]) * sqdet(s[np.ix_(b, a)])
        s_factor = (para + opposite + flip) / 2
    else:
        s_factor = para
    weights["-1"] = s_factor
    error = abs(total - closed * s_factor)
    if not (
        error <= 1e-10
        and -1e-10 <= total <= 1 + 1e-10
        and prob.sum(axis=0).max() <= 1 + 1e-10
    ):
        raise ArithmeticError("degenerate subspace check failed")
    diagonal = float(np.prod(np.abs(np.diag(full)[basis[0]]) ** 2))
    return dict(
        P=total,
        N=len(basis[0]),
        kappa_factors=weights,
        probabilities=prob.tolist(),
        crosscheck=error,
        diagonal_only=diagonal,
    )


def summary(folder):
    pairs = {}
    for label in ("neutral", "ion"):
        rows = {}
        for ns in (100, 140):
            path = folder / f"{label}_{ns}.json"
            data = json.loads(path.read_text())
            valence = label == "neutral"
            g, f = data["initial"], data["final"]
            expected = " 2s2 2p6 3s2 3p6 3d10" + (" 4s1" if valence else "")
            if not (
                g["config"] == "1s2" + expected
                and f["config"] == "1s1" + expected
                and g["n"] == f["n"] + 1 == 28 + valence
                and data["valence"] is valence
                and g["ns"] == f["ns"] == ns
                and g["nucleus"] == f["nucleus"]
                and g["nucleus"]["model"] == "point"
                and all(
                    row["converged"]
                    and row["residual"] <= 1e-8
                    and row["proposal"] <= 1e-7
                    and row["applied"] <= 1e-7
                    and row["rotation"] == "local_stationary_v1"
                    for row in (g, f)
                )
                and data["orthogonality"] <= 1e-9
                and data["radial_crosscheck"] <= 1e-10
            ):
                raise ValueError("inconsistent DF pair")
            tables = {int(k): np.array(v) for k, v in data["blocks"].items()}
            rows[str(ns)] = dict(**project(tables, valence), snapshot=foil.sha256(path))
        delta = abs(rows["100"]["P"] - rows["140"]["P"])
        pairs[label] = dict(**rows, delta=delta, stable=delta < 0.001)
    return pairs


def evaluate_diagnostic(folder):
    """Replay the signed foil and APS comparisons without changing either model."""
    from docs.spectra_tier2.dispersion import compare
    from scripts import cu_k_temperature as series
    from scripts import tier2_cu_report as report

    pairs = summary(folder)
    if not pairs["neutral"]["stable"]:
        raise ArithmeticError("neutral radial gate failed")
    # The ionic counterexample must never select the probability for neutral Cu.
    weights = {name: v["140"]["P"] for name, v in pairs.items()}
    curves, _, _, inputs = compare.curves()
    models = {k: curves[k] for k in ("atomx", "feff")}
    for label, p in weights.items():
        models[label] = p * curves["atomx"]
        models[label + "_feff"] = p * curves["feff"]
    y = series.targets(foil.ARCHIVE)
    rows = {
        str(t): report.compare({m: v[i] for m, v in models.items()}, y[i])
        for i, t in enumerate(series.T)
    }
    rows["cooling"] = report.compare(
        {m: v[0] - v[-1] for m, v in models.items()}, y[0] - y[-1]
    )
    rows.update(report.aps_check({m: v[-1] for m, v in models.items()}))
    reference = compare.HERE / "report.json"
    frozen = json.loads(reference.read_text())
    for name, row in rows.items():
        del row["wins"]  # Compares only the unmodified pair.
        for model in ("atomx", "feff"):
            old = row[model]
            for metric, x in frozen["scores"][name][model].items():
                np.testing.assert_allclose(old[metric], x, atol=1e-9, rtol=0)
            for label, p in weights.items():
                z = row[label + ("_feff" if model == "feff" else "")]
                np.testing.assert_allclose(
                    z["pearson_r"], old["pearson_r"], atol=1e-12, rtol=0
                )
                # Direct spectral residual above vs a norm identity for scalar p.
                for prefix in ("", "high_"):
                    norm = old[prefix + "amplitude"]
                    r = old[prefix + "R"]
                    check = 1 + p * (r - 1) + p * (p - 1) * norm**2
                    np.testing.assert_allclose(
                        z[prefix + "R"], check, atol=1e-12, rtol=0
                    )
    gates = {}
    for case in ("11", "293", "derivative", "cooling"):
        a, b = rows[case]["atomx"], rows[case]["neutral"]
        gates[case] = dict(full=b["R"] <= a["R"], high=b["high_R"] < a["high_R"])
        if case != "cooling":
            gates[case]["amplitude"] = abs(b["high_amplitude"] - 1) < abs(
                a["high_amplitude"] - 1
            )
    sha = foil.sha256
    return dict(
        model="isolated spherical DF spectator overlap, incoherent satellite limit only",
        ns=[100, 140],
        order=7,
        box_bohr=50,
        mode="orbital",
        spin_average=True,
        pairs=pairs,
        scores=rows,
        criteria=gates,
        passed=all(all(g.values()) for g in gates.values()),
        source_sha256={
            p.name: sha(p)
            for p in [
                Path(__file__),
                *(
                    Path(z.__file__)
                    for z in (
                        df,
                        rw,
                        evaluate,
                        compare,
                        series,
                        report,
                        foil,
                        report.aps,
                    )
                ),
            ]
        },
        input_sha256={
            str(p.relative_to(HERE.parent)): sha(p)
            for p in [reference, *inputs, HERE / "protocol.md"]
        },
        experiment=dict(zip(series.MEMBERS, series.DIGESTS, strict=True)),
        aps={k: report.aps.SHA256[k] for k in (report.aps.XDI, report.aps.REDUCER)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--replay",
        action="store_true",
        help="score the stored DF overlaps instead of recomputing them",
    )
    p.add_argument(
        "--atomic-only", action="store_true", help="do not read experimental data"
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    folder = HERE if args.replay else args.output
    if not args.replay:
        atomic(folder)
    if args.atomic_only:
        data = summary(folder)
        name = "probabilities.json"
    else:
        data = evaluate_diagnostic(folder)
        name = "report.json"
    (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for label, pair in (data if args.atomic_only else data["pairs"]).items():
        print(label, pair["140"]["P"], pair["delta"])
    if not args.atomic_only:
        print(data["criteria"], data["passed"])


if __name__ == "__main__":
    main()
