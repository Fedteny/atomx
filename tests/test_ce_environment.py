"""Embedded scalar Ce V reference and electrostatic subtraction contracts."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigvalsh

from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import ce_environment as env
from docs.branch_physics import ce_yag


@pytest.fixture(scope="module")
def host():
    pytest.importorskip("pyscf")
    return ce_yag.host(
        json.loads(Path(env.__file__).with_name("ce_lines.json").read_text())["yag"]
    )


def test_displaced_oxygen_and_charged_cluster(host):
    """Check electrostatic signs and the missing-source cell at a distinct split."""
    from pyscf import lib, scf

    cell, xyz, q, cage = host
    # Synthetic distortion and potential offset to distinguish the original
    # point positions from the quantum sites and the electron from ion sign.
    displaced = cage * 1.01
    offset = 0.065
    with lib.with_omp_threads(1):
        mol = env.molecule(displaced)
        s = mol.intor_symmetric("int1e_ovlp")
        gas, cluster, info = env.solve(
            cell,
            xyz,
            q,
            displaced,
            original_cage=cage,
            boundary=-offset * s,
            boundary_sites=np.full(9, offset),
        )
        np.testing.assert_allclose(cluster.mol.atom_coords()[1:], displaced, atol=1e-13)
        assert gas.mol.ao_labels() == mol.ao_labels()[: gas.mol.nao]
        for mf, name, count in [(gas, "gas", 26), (cluster, "cluster", 106)]:
            assert info[name]["gradient_Ha"] < 1e-6
            assert info[name]["gap_Ha"] > 0
            d = mf.make_rdm1()
            metric = mf.get_ovlp()
            assert np.trace(d @ metric) == pytest.approx(count, abs=1e-8)
            np.testing.assert_allclose(d @ metric @ d, 2 * d, rtol=0, atol=1e-8)
        assert sum(info["cluster"]["mulliken_charges"]) == pytest.approx(-12)
        # Recompute at tighter cutoffs with only central Y omitted, then
        # remove the original oxygen terms analytically, including off-diagonals.
        ref = ewald([cell] * 3, xyz, q, [[0, 0, 0]], 0.28, 42, 6)
        oxygen = mol.intor("int1e_grids", hermi=1, grids=cage).sum(axis=0)
        positive = ref.potential_matrix(mol) + 2 * oxygen + offset * s
        diff = cluster.get_hcore() - scf.hf.get_hcore(mol) + positive
        assert np.max(abs(eigvalsh(diff, s))) < 1e-8
        coords = mol.atom_coords()
        inv_r = 1 / np.linalg.norm(coords[:, None] - cage, axis=2)
        u = ref.at(coords) + 2 * inv_r.sum(axis=1) + offset
        np.testing.assert_allclose(info["site_potential_Ha"], u, rtol=0, atol=1e-10)
        expected = mol.energy_nuc() + mol.atom_charges() @ u
        assert cluster.energy_nuc() == pytest.approx(expected, rel=0, abs=1e-9)


def test_reject_wrong_fragment_or_boundary(host):
    cell, xyz, q, cage = host
    with pytest.raises(ValueError, match="eight oxygen"):
        env.solve(cell, xyz, q, cage[:-1])
    with pytest.raises(ValueError, match="duplicated"):
        env.molecule(np.tile(cage[0], (8, 1)))
    wrong = q.copy()
    i = np.argmin(np.linalg.norm(xyz, axis=1))
    j = np.argmin(np.linalg.norm(xyz - cage[0], axis=1))
    wrong[i], wrong[j] = wrong[j], wrong[i]
    with pytest.raises(ValueError, match="central Y"):
        env.solve(cell, xyz, wrong, cage)
    with pytest.raises(ValueError, match="missing"):
        env.solve(cell, xyz, q, cage * 1.01)
    with pytest.raises(ValueError, match="boundary sites"):
        env.solve(*host, boundary_sites=np.ones(9))
    n = env.molecule(cage).nao
    with pytest.raises(ValueError, match="real symmetric"):
        env.solve(*host, boundary=np.triu(np.ones((n, n))))
