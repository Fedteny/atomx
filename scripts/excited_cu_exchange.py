"""Cu K EXAFS: matched scalar R-matrix exchange and path-order controls."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from atomx import constants
from atomx.angular.recoupling import l_of_kappa
from atomx.numerics.bspline import evaluate
from atomx.potentials import static_field
from atomx.scattering import real_space
from atomx.scattering.r_matrix import cc_potentials, internal_region, solver, surface
from scripts import excited_cu_ms as ms
from scripts import excited_cu_score as protocol


def run(archive):
    config, atom, local = ms.cu_atom()
    direct = static_field.static_hartree_potential(atom)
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
    if sum(b.occupation for b in shells) != 29:
        raise ValueError("incomplete neutral Cu occupation")
    xyz = ms.cu_cluster()
    k = protocol.GRID
    bohr = constants.BOHR_RADIUS_M * 1e10
    radius = np.linalg.norm(xyz[1]) / (2 * bohr)
    offset = local(np.array([radius]))[0]
    energies = 0.5 * (k * bohr) ** 2 * constants.HARTREE_EV
    conditions = {"local": (local, ()), "fock": (direct, shells)}
    arrays = dict(k=k, positions_A=xyz)
    max_residual = 0.0
    for name, (potential, exchange) in conditions.items():
        for n, ng in ((100, 16), (140, 20)):
            prefix = f"{name}_{n}"
            print(prefix, flush=True)
            d = np.column_stack(
                [
                    solver.compute_single_channel(
                        lambda r, field=potential: field(r) - offset,
                        energies,
                        a_au=radius,
                        n_basis=n,
                        l=l,
                        k_spline_order=7,
                        n_gauss=ng,
                        exchange_shells=exchange,
                    ).phase_shift_rad
                    for l in range(13)
                ]
            )
            phases = np.broadcast_to(d[:, None], (len(k), len(xyz), 13))
            result = real_space.k_edge_chi(xyz, k, phases, cubic=True)
            arrays[prefix + "_phases"] = d
            arrays[prefix + "_single"] = result.single
            arrays[prefix + "_full"] = result.full
            max_residual = max(max_residual, result.residual.max())
    dr = max(
        np.max(abs(np.sin(arrays[name + "_100_phases"] - arrays[name + "_140_phases"])))
        for name in conditions
    )
    if not dr <= 1.0e-3:
        raise ArithmeticError(f"unconverged radial phases: {dr}")

    def diff(n, order):
        return arrays[f"fock_{n}_{order}"] - arrays[f"local_{n}_{order}"]

    cross = diff(100, "full") - diff(100, "single")
    fine = diff(140, "full") - diff(140, "single")
    denom = abs(arrays["fock_100_full"]).sum()
    target = protocol.experiment(archive)
    metadata = dict(
        config=config,
        radius_bohr=radius,
        interstitial_Ha=offset,
        model="scalar Schrodinger, spin-averaged frozen P exchange vs local Slater alpha=2/3",
        shells=[(b.label, b.l, b.occupation) for b in shells],
        max_residual=max_residual,
        max_phase_sine_change=dr,
        relative_exchange_L1=abs(diff(100, "full")).sum() / denom,
        relative_cross_L1=abs(cross).sum() / denom,
        relative_cross_change=abs(cross - fine).sum() / denom,
        resolved=bool(abs(cross).sum() > 10 * abs(cross - fine).sum()),
        scores={
            key: protocol.score(k, val, target)
            for key, val in arrays.items()
            if "_100_" in key and not key.endswith("phases")
        },
        sha256={
            Path(f).name: protocol.sha256(Path(f))
            for f in (
                __file__,
                ms.__file__,
                protocol.__file__,
                real_space.__file__,
                evaluate.__file__,
                solver.__file__,
                internal_region.__file__,
                cc_potentials.__file__,
                surface.__file__,
                static_field.__file__,
                ms.dirac_fock.__file__,
                constants.__file__,
            )
        },
    )
    arrays["metadata"] = json.dumps(metadata, indent=2, allow_nan=False)
    return arrays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=protocol.ARCHIVE)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("output must end in .npz")
    arrays = run(args.archive)
    np.savez_compressed(args.output, **arrays)
    print(arrays["metadata"])
