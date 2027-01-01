"""Independent JK, phase-matched scalar and three-factor convergence checks."""

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_environment, ce_joint, ce_project


def test_interactions_use_all_matched_corners():
    # Deliberately non-additive, with unequal adjacent radial increments.
    i, j, k = np.indices((2, 2, 3))
    x = (
        2 * i
        - 3 * j
        + 7 * i * j
        + 11 * k * k
        + 5 * i * k * k
        - 13 * j * k
        + 17 * i * j * k * k
    )
    y = j * k - 2 * i * j
    data = np.stack([x, y, y - x], axis=-1)
    r = ce_joint.increments(data)
    assert len(r) == 7
    np.testing.assert_array_equal(np.asarray(r["auxiliary"])[0, 0, :, 1], [0, 1, 2])
    np.testing.assert_array_equal(
        np.asarray(r["oxygen_auxiliary"])[0, 0, :, 0], [7, 24, 75]
    )
    np.testing.assert_array_equal(np.asarray(r["oxygen_radial"])[0, 1, :, 0], [22, 66])
    np.testing.assert_array_equal(
        np.asarray(r["oxygen_auxiliary_radial"])[0, 0], [[17, 0, -17], [51, 0, -51]]
    )
    for v in r.values():
        a = np.asarray(v)
        np.testing.assert_array_equal(a[..., 2], a[..., 1] - a[..., 0])
    with pytest.raises(ValueError, match="incomplete"):
        ce_joint.increments(data[:1])


@pytest.mark.parametrize("aux", [ce_joint.FULL, ce_joint.AUXILIARIES[1]])
def test_rebuild_keeps_nuclear_and_external_hamiltonian(aux):
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(
            atom="O 0 0 0; H 0 .04 .99; H .82 .1 -.4", basis="sto-3g", verbose=0
        )
        v = mol.intor_symmetric("int1e_r", comp=3)[0] * 0.015
        sites = np.array([0.01, 0.02, 0.03])
        base, _ = ce_environment._reference(mol, potential=v, sites=sites)
        p = base.make_rdm1().copy()
        trial = ce_joint._reference(base, aux)
        ce_joint._audit(trial, aux)
        np.testing.assert_array_equal(p, base.make_rdm1())
        np.testing.assert_allclose(
            trial.get_hcore(), scf.hf.get_hcore(mol) - v, atol=1e-13, rtol=0
        )
        assert trial.energy_nuc() == pytest.approx(
            mol.energy_nuc() + mol.atom_charges() @ sites, abs=1e-12, rel=0
        )
        if aux == ce_joint.FULL:
            dm = trial.make_rdm1()
            eri = mol.intor("int2e", aosym="s1")
            g = np.einsum("pqrs,rs->pq", eri, dm) - 0.5 * np.einsum(
                "prqs,rs->pq", eri, dm
            )
            np.testing.assert_allclose(
                trial.get_fock(), trial.get_hcore() + g, rtol=0, atol=1e-12
            )
            energy = np.sum((trial.get_hcore() + 0.5 * g) * dm) + trial.energy_nuc()
            assert energy == pytest.approx(trial.e_tot, abs=1e-10, rel=0)
        base.ce_fixed_bath = True
        with pytest.raises(ValueError, match="pre-bath"):
            ce_joint._reference(base, aux)


def test_ce_auxiliary_against_full_integrals():
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        base, _ = ce_environment._reference(ce_environment.molecule(None))
        values = []
        methods = []
        for aux in (*ce_joint.AUXILIARIES, ce_joint.FULL):
            mf = (
                base
                if aux == ce_joint.AUXILIARIES[0]
                else ce_joint._reference(base, aux)
            )
            methods.append(mf)
            ce_joint._audit(mf, aux)
            cg, cc, ops, row = ce_project.project(mf, mf)
            np.testing.assert_allclose(cg, cc, atol=1e-12, rtol=0)
            np.testing.assert_allclose(sum(ops.values()), 0, atol=1e-11, rtol=0)
            values.append([row["gas_4f_Ha"], row["gas_5d_Ha"]])
        # Freeze the four-index density and its entire unoccupied 4f shell.
        # Separate representation error from orbital readjustment in HF.
        direct = methods[-1]
        dm = direct.make_rdm1()
        mol = direct.mol
        ell = np.repeat(
            [mol.bas_angular(i) for i in range(mol.nbas)], np.diff(mol.ao_loc_nr())
        )
        # Split both density indices symmetrically, retaining all cross terms.
        dms = np.stack(
            [
                0.5 * (v[:, None] * dm + dm * v[None, :])
                for v in ell == np.arange(ell.max() + 1)[:, None]
            ]
        )
        np.testing.assert_allclose(dms.sum(axis=0), dm, rtol=0, atol=1e-13)
        operators = np.array(direct.get_jk(dm=dms))
        f = cg[:, :7]
        projected = []
        for fit in methods[:-1]:
            delta = np.array(fit.get_jk(dm=dms)) - operators
            errors = np.trace(f.T @ delta @ f, axis1=-2, axis2=-1) * HARTREE_CM1 / 7
            errors[1] *= -0.5
            projected.append(errors)
        for method, errors in zip(ce_joint.AUXILIARIES, projected, strict=True):
            print(
                method, "4f dJ and -dK/2 by occupied angular momentum (cm^-1)", errors
            )
        j, k = projected[0]
        assert abs(j.sum()) < 1 and k.sum() > 1e4
        assert k[2] > 0.9 * k.sum()
        assert np.max(abs(projected[1].sum(axis=1))) < 1
        # The virtual 4f eigenvalue is not secured by a small HF gradient.
        old, new = np.abs(np.array(values[:2]) - values[-1])
        assert old[0] > 0.01
        assert np.all(new < old) and max(new) < 1e-5
        with pytest.raises(ValueError, match="wrong density"):
            ce_joint._audit(base, ce_joint.AUXILIARIES[1])
        with pytest.raises(ValueError, match="unsupported"):
            ce_joint._reference(base, "other")
