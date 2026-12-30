"""Cu scalar elastic exchange shifts from a common nuclear + Hartree reference."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from atomx import constants
from atomx.angular.recoupling import l_of_kappa
from atomx.numerics.bspline import evaluate
from atomx.physics import local_exchange
from atomx.potentials import static_field
from atomx.scattering import real_space
from atomx.scattering.r_matrix import cc_potentials, internal_region, solver, surface
from scripts import cu_k_exchange_diagnosis as diagnosis
from scripts import excited_cu_exchange
from scripts import excited_cu_ms as ms
from scripts import excited_cu_score as frozen


def shifts(factors):
    """Shortest directed arcs in the C=exp(2i delta_p) or B complex plane."""
    unit = {}
    for name, value in factors.items():
        if not np.isfinite(value).all() or np.any(abs(value) == 0):
            raise ValueError("undefined phase")
        unit[name] = value / abs(value)
    arcs = {}
    for key in ("DL", "DF", "LF"):
        a, b = key
        if np.any(abs(unit[a] + unit[b]) < 1e-12):
            raise ValueError("ambiguous antipodal phases")
        arcs[key] = np.angle(unit[b] * unit[a].conj())
    return arcs


def window(coarse, fine, mask):
    """Signed phase shifts, ratios and resolution with the same sign branch."""
    x, y, z = (coarse[key][mask] for key in ("DL", "DF", "LF"))
    a, b, c = (fine[key][mask] for key in ("DL", "DF", "LF"))
    norm = np.linalg.norm
    if not norm(x):
        raise ValueError("zero local shift")
    ordered = (y > 0) & (y < x)
    gap = norm(x) - norm(y)
    limit = 10 * (norm(x - a) + norm(y - b))
    closure = max(abs(y - x - z).max(), abs(b - a - c).max())
    partial_return = bool(
        ordered.all()
        and (b > 0).all()
        and (b < a).all()
        and gap > limit
        and closure <= 1e-9
    )
    ratio = norm(y) / norm(x)
    return dict(
        n=len(x),
        ordered_count=int(ordered.sum()),
        positive_DL=int((x > 0).sum()),
        positive_DF=int((y > 0).sum()),
        signed_mean_rad={s: v[mask].mean() for s, v in coarse.items()},
        rms_rad={s: np.sqrt(np.mean(v[mask] ** 2)) for s, v in coarse.items()},
        relative_rms_DF_DL=ratio,
        norm_gap_rad=gap,
        ten_grid_changes_rad=limit,
        arc_closure_error_rad=closure,
        partial_return=partial_return,
        less_than_half=bool(partial_return and ratio < 0.5),
    )


def phases(potential, shells, offset, radius, k, n, ng):
    """Use exactly the frozen local boundary for every endpoint."""
    bohr = constants.BOHR_RADIUS_M * 1e10
    energies = 0.5 * (k * bohr) ** 2 * constants.HARTREE_EV
    return np.column_stack(
        [
            solver.compute_single_channel(
                lambda r: potential(r) - offset,
                energies,
                a_au=radius,
                l=ell,
                n_basis=n,
                k_spline_order=7,
                n_gauss=ng,
                exchange_shells=shells,
            ).phase_shift_rad
            for ell in range(13)
        ]
    )


def replay(d, xyz, k, reference, model, n):
    """Verify both propagation orders and form the coherent complex factors."""
    table = np.broadcast_to(d[:, None], (len(k), len(xyz), 13))
    result = real_space.k_edge_chi(xyz, k, table, cubic=True)
    center = np.exp(2j * d[:, 1])
    pieces = diagnosis.shell_return(k * np.linalg.norm(xyz[1]), d, len(xyz) - 1)
    shell = pieces.sum(axis=1)
    if np.any(abs(shell) <= 1e-12 * abs(pieces).sum(axis=1)):
        raise ValueError("near cancellation makes the return phase ambiguous")
    check = diagnosis._check
    errors = dict(
        residual=check(result.residual, np.zeros_like(k)),
        identity=check(result.single, (center * shell).real),
    )
    if model != "D":
        name = {"L": "local", "F": "fock"}[model]
        prefix = f"exchange_{name}_{n}_"
        errors.update(
            phase_sine=check(
                np.sin(d - reference[prefix + "phases"]), np.zeros_like(d)
            ),
            single=check(result.single, reference[prefix + "single"]),
            full=check(result.full, reference[prefix + "full"]),
        )
    print(n, model, errors, flush=True)
    return center, shell, errors


def run(inputs):
    source, manifest = inputs / "results.npz", inputs / "metrics.json"
    info = json.loads(manifest.read_text())
    old = info["exchange"]
    files = [source, manifest, Path(__file__)]
    files.extend(
        Path(module.__file__)
        for module in (
            excited_cu_exchange,
            ms,
            frozen,
            diagnosis,
            real_space,
            constants,
            ms.dirac_fock,
            evaluate,
            local_exchange,
            static_field,
            solver,
            internal_region,
            cc_potentials,
            surface,
        )
    )
    hashes = {p.name: frozen.sha256(p) for p in files}
    if hashes[source.name] != info["results_sha256"]:
        raise ValueError("changed phase archive")
    # Propagation has since gained optional leg factors. Require an unchanged
    # radial problem and explicitly replay the unattenuated propagation below.
    for name, value in old["sha256"].items():
        if name != "real_space.py" and hashes[name] != value:
            raise ValueError(f"changed frozen source: {name}")
    k = frozen.GRID
    xyz = ms.cu_cluster()
    radius = np.linalg.norm(xyz[1]) / (2 * (constants.BOHR_RADIUS_M * 1e10))
    offset = old["interstitial_Ha"]
    config, atom, local = ms.cu_atom()
    direct = static_field.static_hartree_potential(atom, include_exchange=False)
    r = np.array([radius])
    np.testing.assert_allclose(local(r)[0], offset, atol=1e-10, rtol=0)
    orbitals = atom.orbitals_by_subshell()
    shells = tuple(
        solver.ExchangeShell(
            sub.label,
            l_of_kappa(sub.kappa),
            sub.occupation,
            partial(evaluate.eval_P, orbitals[sub.n, sub.kappa][0], atom._bsp_data),
        )
        for sub in atom.subshells
    )
    if (
        config != old["config"]
        or radius != old["radius_bohr"]
        or [[s.label, s.l, s.occupation] for s in shells] != old["shells"]
        or sum(s.occupation for s in shells) != 29
    ):
        raise ValueError("changed Cu atomic identity")
    report = dict(
        sha256=hashes,
        archived_real_space_sha256=old["sha256"]["real_space.py"],
        config=config,
        shells=old["shells"],
        radius_bohr=radius,
        offset_Ha=offset,
        direct_at_boundary_Ha=direct(r)[0],
        local_minus_direct_at_boundary_Ha=local(r)[0] - direct(r)[0],
        k_Ainv=k.tolist(),
        checks={},
    )
    operators = {"L": (local, ()), "F": (direct, shells), "D": (direct, ())}
    coarse = {}
    angles = {}
    refinement = {}
    with np.load(source) as archive:
        if (
            json.loads(archive["exchange_metadata"].item()) != old
            or not np.array_equal(k, archive["exchange_k"])
            or not np.array_equal(xyz, archive["exchange_positions_A"])
        ):
            raise ValueError("changed archive inputs")
        for n, ng in ((100, 16), (140, 20)):
            c, b = {}, {}
            for model, (field, exchange) in operators.items():
                d = phases(field, exchange, offset, radius, k, n, ng)
                if n == 100:
                    coarse[model] = d
                else:
                    err = abs(np.sin(d - coarse[model])).max()
                    if not err <= 1e-3:
                        raise ArithmeticError(f"radial phase did not converge: {err}")
                    refinement[model] = err
                c[model], b[model], errors = replay(d, xyz, k, archive, model, n)
                report["checks"][f"{model}_{n}"] = errors
            angles[n] = {
                "delta_p": {key: val / 2 for key, val in shifts(c).items()},
                "arg_B": shifts(b),
            }
    report["max_grid_phase_sine"] = refinement
    for channel, values in angles[100].items():
        report[channel] = {
            "low": window(values, angles[140][channel], k < 6),
            "high": window(values, angles[140][channel], k >= 6),
            "signed_rad": {key: values[key].tolist() for key in ("DL", "DF")},
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/excited_chain",
    )
    args = parser.parse_args()
    report = run(args.inputs)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
