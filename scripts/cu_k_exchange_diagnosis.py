"""Cu K response to exchange on the absorber and first shell, with no fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from atomx.scattering import real_space
from scripts import excited_cu_score as frozen

ORDERS = ("single", "full")
CASES = ("LL", "FL", "LF", "FF")
GROUPS = {"sp": slice(0, 2), "d": slice(2, 3), "higher": slice(3, None)}
TOL = 1e-9


def shell_return(x, delta, count):
    """Complex K single-scattering return [k,l], before central phase.

    x=kR. For the isotropic p trace, outgoing and returning legs are
    gradients of the outgoing monopole expansion. The angular addition
    theorem gives sums of squared radial and tangential derivatives.
    These are products of two outgoing waves, without conjugation.
    """
    ell = np.arange(delta.shape[1])
    x = x[:, None]
    h = spherical_jn(ell, x) + 1j * spherical_yn(ell, x)
    hp = spherical_jn(ell, x, True) + 1j * spherical_yn(ell, x, True)
    legs = (2 * ell + 1) * (hp**2 + ell * (ell + 1) * (h / x) ** 2)
    return count * legs * np.expm1(2j * delta) / 2


def polar_components(left, right):
    """Project per-l differences along/across the total angular bisector.

    The sums of the two outputs are the symmetric magnitude and phase
    changes in the coherent shell return. Individual channels remain signed.
    """
    totals = np.stack((left.sum(axis=1), right.sum(axis=1)))
    scale = np.stack((abs(left).sum(axis=1), abs(right).sum(axis=1)))
    if np.any(abs(totals) <= 1e-12 * scale):
        raise ValueError("undefined phase of a vanishing coherent return")
    unit = totals / abs(totals)
    direction = unit.sum(axis=0)
    if np.any(abs(direction) < 1e-12):
        raise ValueError("antipodal phases have no unique bisector")
    axis = (direction / abs(direction))[:, None]
    change = right - left
    magnitude = axis * (axis.conj() * change).real
    phase = change - magnitude
    _check(magnitude.sum(axis=1), (abs(totals[1]) - abs(totals[0])) * unit.mean(axis=0))
    _check(phase.sum(axis=1), (unit[1] - unit[0]) * abs(totals).mean(axis=0))
    return magnitude, phase


def _check(actual, expected):
    if np.shape(actual) != np.shape(expected):
        raise ValueError("different spectrum shapes")
    error = np.max(abs(actual - expected))
    if not error <= TOL:
        raise ArithmeticError(f"exchange reconstruction failed, max error {error}")
    return error


def site_components(rows):
    """Exact symmetric site contributions and the two-factor interaction."""
    center = rows["FL"] - rows["LL"]
    shell = rows["LF"] - rows["LL"]
    cross = rows["FF"] - rows["LL"] - center - shell
    return {
        "center_only": center,
        "shell_only": shell,
        "cross": cross,
        "center": center + cross / 2,
        "shell": shell + cross / 2,
        "total": rows["FF"] - rows["LL"],
    }


def decompose(k, xyz, delta, archived, n):
    """Replay both endpoints, then compute the two mixed counterfactuals."""
    radius = np.linalg.norm(xyz[1])
    factors = {
        tag: shell_return(k * radius, p, len(xyz) - 1) for tag, p in delta.items()
    }
    c = {tag: np.exp(2j * p[:, 1]) for tag, p in delta.items()}
    rows = {kind: {} for kind in ORDERS}
    checks = {"residual": 0.0, "endpoint": 0.0, "single": 0.0}
    for case in CASES:
        center, shell = case
        phases = np.broadcast_to(
            delta[shell][:, None, :], (len(k), len(xyz), 13)
        ).copy()
        phases[:, 0, :] = delta[center]
        result = real_space.k_edge_chi(xyz, k, phases, cubic=True)
        checks["residual"] = max(checks["residual"], result.residual.max())
        checks["single"] = max(
            checks["single"],
            _check(result.single, (c[center] * factors[shell].sum(axis=1)).real),
        )
        rows["single"][case] = result.single
        rows["full"][case] = result.full
        if case in ("LL", "FF"):
            model = "local" if case == "LL" else "fock"
            for kind in ORDERS:
                checks["endpoint"] = max(
                    checks["endpoint"],
                    _check(rows[kind][case], archived[f"exchange_{model}_{n}_{kind}"]),
                )
    parts = {kind: site_components(d) for kind, d in rows.items()}
    single = parts["single"]
    mean_center = (c["L"] + c["F"]) / 2
    magnitude, phase = polar_components(factors["L"], factors["F"])
    for name, array in (
        ("magnitude", magnitude),
        ("phase", phase),
        ("net", factors["F"] - factors["L"]),
    ):
        per_l = (mean_center[:, None] * array).real
        if name != "net":
            single[name] = per_l.sum(axis=1)
        for group, domain in GROUPS.items():
            single[name + "_" + group] = per_l[:, domain].sum(axis=1)
    _check(single["magnitude"] + single["phase"], single["shell"])
    _check(sum(single["net_" + g] for g in GROUPS), single["shell"])
    for comp in parts.values():
        _check(comp["center"] + comp["shell"], comp["total"])
    return rows, parts, checks, factors


def signed_R(k, left, right, component, target):
    """Exact contribution to R(right) - R(left) for one additive component."""
    return np.dot(k**2 * component, k**2 * (left + right) - 2 * target) / np.dot(
        target, target
    )


def rank_changes(metrics, keys):
    """Report the top two terms' separation against radial discretization."""
    ranked = sorted(keys, key=lambda name: metrics[name]["norm"], reverse=True)
    a, b = ranked[:2]
    gap = metrics[a]["norm"] - metrics[b]["norm"]
    bound = 10 * (metrics[a]["grid_change"] + metrics[b]["grid_change"])
    return {
        "rank": ranked,
        "gap": gap,
        "ten_grid_changes": bound,
        "resolved": bool(gap > bound),
    }


def run(inputs, archive):
    source = inputs / "results.npz"
    manifest = inputs / "metrics.json"
    info = json.loads(manifest.read_text())
    if frozen.sha256(source) != info["results_sha256"]:
        raise ValueError("unexpected phase archive")
    scores = info["cu_k"]
    if scores["reference"]["sha256"] != frozen.DIGEST:
        raise ValueError("unexpected foil reference")
    files = [
        Path(__file__),
        Path(real_space.__file__),
        Path(frozen.__file__),
        source,
        manifest,
    ]
    summary = {
        "sha256": {p.name: frozen.sha256(p) for p in files},
        "experiment": scores["reference"],
        "feff10": scores["scores"]["feff10"],
        "checks": {},
    }
    with np.load(source) as archive_data:
        k, xyz = archive_data["cu-ms_k"], archive_data["cu-ms_positions_A"]
        if (
            not np.array_equal(k, frozen.GRID)
            or not np.array_equal(k, archive_data["exchange_k"])
            or not np.array_equal(xyz, archive_data["exchange_positions_A"])
            or xyz.shape != (13, 3)
            or np.any(xyz[0])
            or set(map(tuple, xyz[1:])) != set(frozen.NEIGHBORS)
            or json.loads(archive_data["exchange_metadata"].item()) != info["exchange"]
        ):
            raise ValueError("inconsistent Cu geometry, exchange metadata or grid")
        parts = {}
        out = {"k": k}
        for n in (100, 140):
            phases = {
                key: archive_data[f"exchange_{model}_{n}_phases"]
                for key, model in (("L", "local"), ("F", "fock"))
            }
            if any(
                v.shape != (61, 13) or not np.isrealobj(v) or not np.isfinite(v).all()
                for v in phases.values()
            ):
                raise ValueError("invalid Cu phases")
            responses, parts[n], checks, returns = decompose(
                k, xyz, phases, archive_data, n
            )
            if n == 100:
                rows, factors, delta = responses, returns, phases
            summary["checks"][n] = checks
            print("basis", n, "checks", checks, flush=True)
    target = frozen.experiment(archive)
    for kind in ORDERS:
        table = rows[kind]
        out.update({kind + "_" + tag: row for tag, row in table.items()})
        scores = {case: frozen.score(k, row, target) for case, row in table.items()}
        for case, model in (("LL", "local"), ("FF", "fock")):
            old = info["exchange"]["scores"][f"{model}_100_{kind}"]
            for key in old:
                _check(scores[case][key], old[key])
        metrics = {}
        for name, value in parts[100][kind].items():
            out[kind + "_delta_" + name] = value
            metrics[name] = dict(
                norm=np.linalg.norm(k**2 * value),
                grid_change=np.linalg.norm(k**2 * (value - parts[140][kind][name])),
                relative_L1=abs(value).sum() / abs(table["FF"]).sum(),
                signed_delta_R=signed_R(k, table["LL"], table["FF"], value, target),
            )
        _check(
            metrics["total"]["signed_delta_R"], scores["FF"]["R"] - scores["LL"]["R"]
        )
        summary[kind] = dict(
            scores=scores,
            components=metrics,
            sites=rank_changes(metrics, ("center", "shell")),
        )
    metrics = summary["single"]["components"]
    summary["single"]["polar"] = rank_changes(metrics, ("magnitude", "phase"))
    summary["single"]["waves"] = rank_changes(metrics, ["net_" + g for g in GROUPS])
    out.update({"shell_" + tag: value for tag, value in factors.items()})
    b = {tag: v.sum(axis=1) for tag, v in factors.items()}
    c_shift = np.angle(np.exp(2j * (delta["F"][:, 1] - delta["L"][:, 1])))
    b_shift = np.angle(b["F"] * b["L"].conj())
    summary["phase_diagnostics"] = {
        "central_rms_rad": np.sqrt(np.mean(c_shift**2)),
        "shell_rms_rad": np.sqrt(np.mean(b_shift**2)),
        "combined_rms_rad": np.sqrt(
            np.mean(np.angle(np.exp(1j * (c_shift + b_shift))) ** 2)
        ),
        "same_sign_count": int(np.sum(c_shift * b_shift > 0)),
        "shell_relative_magnitude": np.linalg.norm(abs(b["F"]) - abs(b["L"]))
        / np.linalg.norm(abs(b["L"])),
        "delta_l_mod_pi_rms_rad": np.sqrt(
            np.mean((np.angle(np.exp(2j * (delta["F"] - delta["L"]))) / 2) ** 2, axis=0)
        ).tolist(),
    }
    return summary, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/excited_chain",
    )
    parser.add_argument("--archive", type=Path, default=frozen.ARCHIVE)
    args = parser.parse_args()
    report, arrays = run(args.inputs, args.archive)
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output / "exchange.npz", **arrays)
    report["sha256"]["exchange.npz"] = frozen.sha256(args.output / "exchange.npz")
    (args.output / "exchange.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
