"""Frozen first-shell Cu K EXAFS control, elastic scattering only."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from atomx import constants
from atomx.angular import spinor_harmonics, wigner
from atomx.methods import dirac_fock
from atomx.numerics.shooting import dirac_continuum, dirac_coulomb
from atomx.potentials import static_field
from atomx.scattering import real_space


def cu_cluster():
    """fcc Cu absorber and first 12 neighbors, in angstrom."""
    return (
        3.615
        / 2
        * np.array(
            [(0, 0, 0)]
            + [p for p in product((-1, 0, 1), repeat=3) if sum(map(abs, p)) == 2]
        )
    )


def cu_atom():
    config = "1s2 2s2 2p6 3s2 3p6 3d10 4s1"
    solver = dirac_fock.DFSolver.from_configuration(
        29, config, ns=100, ks=7, r_max=50, nuclear="point"
    )
    atom = solver.solve(tol=1e-8, max_iter=300, mode="orbital")
    if not atom.converged:
        raise RuntimeError("neutral Cu atomic DF did not converge")
    v = static_field.static_hartree_potential(
        atom, include_exchange=True, exchange="slater", alpha_x=2 / 3
    )
    return config, atom, v


def run():
    xyz = cu_cluster()
    k = np.arange(30, 91) / 10
    bohr = constants.BOHR_RADIUS_M * 1e10
    radius = np.linalg.norm(xyz[1]) / (2 * bohr)
    config, atom, v = cu_atom()
    print("neutral Cu DF converged, computing scattering phases", flush=True)
    scalar, spin = real_space.spherical_phases(k * bohr, v, radius, 14)
    # Check the radial sampling separately at both ends and the midpoint.
    sample = np.array([0, 30, 60])
    _, fine_spin = real_space.spherical_phases(
        k[sample] * bohr, v, radius, 14, n_grid=4000
    )
    refinement = np.max(abs(np.sin(fine_spin - spin[sample])))
    print("maximum sin(delta_fine - delta)", refinement, flush=True)

    def compute(lmax):
        phases = np.broadcast_to(
            scalar[:, None, : lmax + 1], (len(k), len(xyz), lmax + 1)
        )
        print("starting lmax", lmax, flush=True)
        return real_space.k_edge_chi(xyz, k, phases, cubic=True)

    base, check = compute(12), compute(14)
    change = np.max(abs(check.full - base.full))
    metadata = dict(
        lattice_A=3.615,
        radius_bohr=radius,
        config=config,
        converged=True,
        model="neutral atomic DF density, local Slater alpha=2/3, elastic spheres, scalar phase centroid",
        interstitial_Ha=v(np.array([radius]))[0],
        phase_refinement_max_sine=refinement,
        max_spin_split_rad=np.max(
            abs(np.angle(np.exp(2j * (spin[..., 1] - spin[..., 0]))))
        )
        / 2,
        lmax=[12, 14],
        channels=[base.channels, check.channels],
        max_residual=max(base.residual.max(), check.residual.max()),
        max_abs_chi_change=change,
        lmax_gate=bool(change < 0.005),
        sha256={
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                __file__,
                constants.__file__,
                real_space.__file__,
                wigner.__file__,
                spinor_harmonics.__file__,
                dirac_continuum.__file__,
                dirac_coulomb.__file__,
                static_field.__file__,
                dirac_fock.__file__,
            )
        },
    )
    return dict(
        k=k,
        single=base.single,
        full=base.full,
        residual=base.residual,
        single_l14=check.single,
        full_l14=check.full,
        residual_l14=check.residual,
        positions_A=xyz,
        scalar_phases=scalar,
        spin_phases=spin,
        refined_k=k[sample],
        refined_spin=fine_spin,
        metadata=json.dumps(metadata, indent=2, allow_nan=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("output must end in .npz")
    arrays = run()
    np.savez_compressed(args.output, **arrays)
    print(arrays["metadata"])
