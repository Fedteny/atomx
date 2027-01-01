"""Charge bookkeeping, AO operators and induced fields of an explicit compensator."""

import numpy as np
import pytest

from docs.branch_physics import ce_bath, ce_host
from docs.branch_physics import ce_compensation as defect

pytest.importorskip("pyscf")
from pyscf import lib, scf


@pytest.mark.parametrize("exafs", [True, False])
def test_parent_and_relaxed_coordination(exafs):
    shape = ce_host.geometry(exafs)
    octa, fo = defect.site(shape, "octahedral")
    tetra, ft = defect.site(shape, "tetrahedral")
    assert sorted(fo) == list(range(10, 14)) and sorted(ft) == [8, 9]
    assert octa in fo and tetra in ft
    with pytest.raises(ValueError, match="choose"):
        defect.site(shape, "nearest")
    with pytest.raises(ValueError, match="single Al"):
        defect.region(shape, 18, "Mg", "6-31g")


@pytest.mark.parametrize(
    "species,site,net", [("Mg", "octahedral", 0), ("Al", "tetrahedral", 1)]
)
def test_explicit_core_and_induced_field(species, site, net):
    shape = ce_host.geometry(True)
    i, _ = defect.site(shape, site)
    with lib.with_omp_threads(1):
        _, mol, rest = defect.region(shape, i, species, "6-31g")
        assert mol.nelectron == 106 and rest.nelectron == 0
        assert mol.charge + rest.charge - 29 == net
        assert mol.atom_pure_symbol(9) == species
        op, nuclear = defect._core(mol, rest)
        full = mol + rest
        np.testing.assert_allclose(
            scf.hf.get_hcore(full)[: mol.nao, : mol.nao],
            scf.hf.get_hcore(mol) + op,
            atol=1e-10,
            rtol=0,
        )
        assert full.energy_nuc() == pytest.approx(
            mol.energy_nuc() + rest.energy_nuc() + mol.atom_charges() @ nuclear,
            abs=1e-9,
            rel=0,
        )
        a, const, field, u, bath = defect._bath(mol, rest, shape, 0.5)
        cell, s, q, old, new, _ = shape
        points = ce_bath._centers(cell, s, q, old[:8], 0.5)
        # Sum the complete defect twice, once by region and once by site.
        charges = np.repeat([30.0, 8.0, 3.0], [1, 8, 14])
        charges[1 + i] = mol.atom_charge(9)
        parent = np.repeat([3.0, -2.0, 3.0], [1, 8, 14])
        z = np.zeros(3)
        expected = ce_bath._sources(
            points, np.vstack((z, new)), charges
        ) - ce_bath._sources(points, np.vstack((z, old)), parent)
        np.testing.assert_allclose(expected, const, rtol=0, atol=1e-12)
        # Differentiate the actual exterior energy including its linear term.
        packed = np.random.default_rng(57).normal(size=(2, field.shape[1])) * 0.02
        x, d = packed

        def energy(x):
            src = const + field @ x
            return -0.5 * (src @ np.linalg.solve(a, src))

        step = 1e-3
        fd = (energy(x + step * d) - energy(x - step * d)) / (2 * step)
        assert fd == pytest.approx(-((bath @ d) @ (u + bath @ x)), abs=1e-8)
