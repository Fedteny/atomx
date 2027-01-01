"""Small nonorthogonal-system controls for the hard electron constraints."""

import numpy as np
import pytest

from docs.branch_physics import ce_ionic


@pytest.fixture(scope="module")
def cluster():
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    with lib.with_omp_threads(1):
        atoms = (
            "H 0 0 0; H 0 .04 .69; H 2 0 0; H 2.1 .73 .03;"
            "H .3 2 .1; H .1 2 .79; H 2 2 0; H 2.8 2 .16"
        )
        mf = scf.RHF(gto.M(atom=atoms, basis="sto-3g", verbose=0)).density_fit(
            auxbasis="weigend"
        )
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        mf.ce_fixed_bath = True
        z = np.random.default_rng(982).normal(size=(4, 8, 8))
        bath = lib.pack_tril(0.004 * (z + z.transpose(0, 2, 1)))
        mo = mf.mo_coeff
        first = mo[:, [4]] * np.cos(0.16) + mo[:, [2]] * np.sin(0.16)
        second = mo[:, [5]] * np.cos(0.12) + mo[:, [1]] * np.sin(0.12) + 0.2 * first
        yield mf, bath, first, second


def test_population_and_release(cluster):
    row = ce_ionic._experiment(*cluster)
    assert row["dimensions"] == [1, 1, 6]
    assert row["original_population"] == pytest.approx(
        dict(first=2 * np.sin(0.16) ** 2, second=2 * np.sin(0.12) ** 2)
    )
    assert sum(row["locked_population"].values()) < 1e-20
    assert row["penalty_eV"] > 0
    assert row["locked"]["gradient_Ha"] < 1e-7
    assert row["forbidden_gradient_Ha"] > 1e-3
    assert row["released"]["change_Ha"] == pytest.approx(0, abs=1e-10)
    assert row["release_projector_error"] < 1e-7


def test_energy_and_directional_derivatives(cluster):
    from pyscf import ao2mo, lib

    mf, bath, first, second = cluster
    mo, s = mf.mo_coeff, mf.get_ovlp()
    _, q, _ = ce_ionic._basis(s, mo, first, second)
    occ, fock, row = ce_ionic._scf(mf, bath, q, mo[:, :4])
    eri = ao2mo.restore(1, mf.with_df.get_eri(), len(s))
    b = lib.unpack_tril(bath)

    def energy(c):
        dm = 2 * c @ c.T
        j = np.einsum("ijkl,kl->ij", eri, dm)
        k = np.einsum("ikjl,kl->ij", eri, dm)
        v = np.einsum("pij,ij->p", b, dm - mf.make_rdm1())
        return (
            mf.energy_nuc()
            + np.vdot(dm, mf.get_hcore() + 0.5 * j - 0.25 * k)
            - 0.5 * v @ v
        )

    assert energy(occ) == pytest.approx(row["energy_Ha"], abs=1e-10)
    virt = q[:, 0] - occ @ (occ.T @ s @ q[:, 0])
    virt /= np.sqrt(virt @ s @ virt)
    for d in [first[:, 0], virt]:
        k = np.argmax(abs(d @ fock @ occ))

        def rot(x, k=k, d=d):
            c = occ.copy()
            c[:, k] = occ[:, k] * np.cos(x) + d * np.sin(x)
            return energy(c)

        value = (rot(1e-5) - rot(-1e-5)) / 2e-5
        assert value == pytest.approx(4 * d @ fock @ occ[:, k], abs=1e-8)
        if d is virt:
            assert abs(value) < 1e-7
        else:
            assert abs(value) > 1e-3


def test_shell_priority_and_dependent_constraints(cluster):
    mf, _, first, second = cluster
    mo, s = mf.mo_coeff, mf.get_ovlp()
    mg, q, _ = ce_ionic._basis(s, mo, first, second)
    mg2, q2, _ = ce_ionic._basis(s, mo, first, second + 0.7 * first)
    np.testing.assert_allclose(mg, mg2, atol=1e-12)
    np.testing.assert_allclose(q @ q.T, q2 @ q2.T, atol=1e-12)
    with pytest.raises(ValueError, match="projection"):
        ce_ionic._basis(s, mo, first, first)
    with pytest.raises(ValueError, match="orthonormal"):
        ce_ionic._basis(s, mo, 2 * first, second)


def test_invalid_subspaces_and_bath(cluster):
    mf, bath, first, second = cluster
    mo, s = mf.mo_coeff, mf.get_ovlp()
    _, q, _ = ce_ionic._basis(s, mo, first, second)
    with pytest.raises(ValueError, match="metric frame"):
        ce_ionic._scf(mf, bath, q[:, :4], mo[:, :4])
    with pytest.raises(ValueError, match="external field"):
        ce_ionic._scf(mf, bath[:, :-1], q, mo[:, :4])
    with pytest.raises(ArithmeticError, match="singular"):
        ce_ionic._scf(mf, bath, q, np.column_stack((first, mo[:, :3])))
