"""One N2 1s hole, fully uncontracted def2-TZVP, shared RKS -> ROKS or UKS."""

import argparse
import json
from pathlib import Path

import numpy as np

from docs.non_xas import xps


def spin_square(alpha, beta, s):
    """Collinear Slater determinant diagnostic, occupied columns only."""
    ms = (alpha.shape[1] - beta.shape[1]) / 2
    return (
        ms * (ms + 1) + beta.shape[1] - np.linalg.norm(alpha.conj().T @ s @ beta) ** 2
    )


def final(ground, shells, xyz, ref, frozen, unrestricted):
    mf = xps.scf(xyz, shells, 1, "SCAN", 3)
    if unrestricted:
        mf = mf.to_uks()
    s = mf.get_ovlp()
    np.testing.assert_allclose(s, ground.get_ovlp(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(mf.get_hcore(), ground.get_hcore(), atol=1e-10, rtol=0)
    if (mf.xc, mf.grids.level, mf.small_rho_cutoff) != ("SCAN", 3, 0.0):
        raise ValueError("changed functional or grid")

    def mom(c, e):
        return xps.core.adapter._mom_core_hole_occ(c, e, s, ref, 13, 1)

    def get_occ(mo_energy, mo_coeff):
        if not unrestricted:
            return mom(mo_coeff, mo_energy)[0]
        occ_a = mom(mo_coeff[0], mo_energy[0])[0]
        occ_b = mom(mo_coeff[1], mo_energy[1])[0]
        return np.asarray([occ_a > 0, occ_b == 2], dtype=float)

    mf.get_occ = get_occ
    frozen_energy = mf.energy_tot(dm=frozen)
    mf.kernel(dm0=frozen.copy())
    c, e, o = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    np.testing.assert_array_equal(get_occ(e, c), o)
    gradient = np.linalg.norm(mf.get_grad(c, o))
    if not mf.converged or not gradient <= 1e-5:
        raise ArithmeticError("SCF or gradient failure")
    if not unrestricted:
        c, e, o = (c, c), (e, e), (o > 0, o == 2)
    traces = np.einsum("sij,ji->s", mf.make_rdm1(), s)
    np.testing.assert_allclose(traces, [7, 6], atol=1e-7, rtol=0)
    lo, hi = ground.mol.aoslice_by_atom()[0, 2:]
    channels = {}
    occupied = []
    for spin, coeff, eps, occ, target in zip(
        ("alpha", "beta"), c, e, o, (1, 0), strict=True
    ):
        _, idx, overlap = mom(coeff, eps)
        weight = xps.projection(coeff[:, idx], s, lo, hi)
        orth = np.max(abs(coeff.T @ s @ coeff - np.eye(coeff.shape[1])))
        if not (
            occ[idx] == target
            and 0.9 <= overlap <= 1 + 1e-7
            and 0.9 <= weight <= 1 + 1e-7
            and orth <= 1e-7
        ):
            raise ArithmeticError(f"lost orbital in {spin}")
        occupied.append(coeff[:, occ > 0])
        channels[spin] = dict(
            index=idx, overlap=overlap, weight=weight, orthogonality=orth
        )
    s2 = spin_square(*occupied, s)
    np.testing.assert_allclose(s2, mf.spin_square()[0], atol=1e-7, rtol=0)
    if not unrestricted:
        np.testing.assert_allclose(s2, 0.75, atol=1e-7, rtol=0)
    return dict(
        energy_Ha=mf.e_tot,
        binding_eV=(mf.e_tot - ground.e_tot) * xps.core.constants.HARTREE_EV,
        frozen_energy_Ha=frozen_energy,
        gradient_Ha=gradient,
        cycles=mf.cycles,
        traces=traces.tolist(),
        channels=channels,
        s2=s2,
        s2_near_doublet=bool(abs(s2 - 0.75) <= 0.05),
    )


def run(path):
    import pyscf
    from pyscf import gto

    pyscf.lib.num_threads(1)
    _, cas, xyz, n = xps.inputs(path)["nitrogen"]
    shells = {"N": gto.uncontract(gto.basis.load("def2-tzvp", "N"))}
    ground = xps.scf(xyz, shells, 0, "SCAN", 3)
    ground.kernel()
    initial = xps.core.verify(ground, n)
    s = ground.get_ovlp()
    lo, hi = ground.mol.aoslice_by_atom()[0, 2:]
    idx = np.flatnonzero((ground.mo_occ == 2) & (ground.mo_energy < -5))
    if len(idx) != 2 or n != 14:
        raise ValueError("unexpected N2 core space")
    ref, weight, gap = xps.localize(ground.mo_coeff[:, idx], s, lo, hi)
    one = np.asarray(ground.make_rdm1()) / 2
    frozen = np.stack([one, one - np.outer(ref, ref)])
    ro = final(ground, shells, xyz, ref, frozen, False)
    u = final(ground, shells, xyz, ref, frozen, True)
    np.testing.assert_allclose(
        ro["frozen_energy_Ha"], u["frozen_energy_Ha"], atol=1e-9, rtol=0
    )
    return dict(
        source=xps.sources() | {"nitrogen.py": xps.core.sha(__file__)},
        coordinates_sha256=xps.core.sha(path),
        cas=cas,
        atom_index=0,
        pyscf=pyscf.__version__,
        HARTREE_EV=xps.core.constants.HARTREE_EV,
        model="Gaussian nuclei sfX2C-1e SCAN grid 3, fully uncontracted def2-TZVP",
        initial=initial,
        initial_weight=weight,
        gap=gap,
        ROKS=ro,
        UKS=u,
        UKS_minus_ROKS_eV=u["binding_eV"] - ro["binding_eV"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.geometry), indent=2, allow_nan=False) + "\n"
    )
