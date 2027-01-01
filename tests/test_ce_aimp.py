"""Independent four-center checks of the exterior short-range operators."""

import numpy as np
import pytest

from docs.branch_physics import ce_aimp as aim
from docs.branch_physics import ce_angles, ce_environment, ce_outer_exact


@pytest.fixture(scope="module")
def cell():
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        yield ce_angles.geometry("B_dir")


@pytest.mark.parametrize("basis", aim.OXYGEN)
def test_penetration_and_exchange(cell, basis):
    from pyscf import gto, scf

    a, d, k, b, meta = aim.ion(cell, basis)
    assert meta["gradient_Ha"] < 1e-9 and max(meta["orbital_Ha"]) < 0
    p = cell[3][:1]
    x = gto.M(atom="He .31 -.1 .23", basis="cc-pvdz", verbose=0)
    op, nuclear = aim.penetration(x, p, np.ones(1), aim.gaussians(a, d))
    moved = a.set_geom_(p, unit="Bohr", inplace=False)
    both = x + moved
    dm = np.zeros((both.nao, both.nao))
    dm[x.nao :, x.nao :] = d
    j, ex = scf.hf.get_jk(both, dm)
    expected = j[: x.nao, : x.nao] - 10 * x.intor("int1e_grids", hermi=1, grids=p)[0]
    np.testing.assert_allclose(op, expected, atol=5e-12, rtol=0)
    r = np.linalg.norm(x.atom_coord(0) - p[0])
    at = moved.intor("int1e_grids", hermi=1, grids=x.atom_coords())[0]
    assert nuclear == pytest.approx(2 * (10 / r - np.sum(at * d)), abs=1e-11)
    # Compare the cluster off-diagonal AO elements in the full primitive product.
    contracted = ce_outer_exact.contract(basis, a, d)
    exact = ce_outer_exact.cross(x, contracted, p[0])
    np.testing.assert_allclose(exact, ex[: x.nao, : x.nao] * 0.5, rtol=0, atol=1e-11)
    with pytest.raises(ArithmeticError, match="density"):
        ce_outer_exact.contract(basis, a, d + np.eye(a.nao))
    # Within the specified ionic span the spectral K must be exact.
    s = a.intor_symmetric("int1e_ovlp")
    np.testing.assert_allclose(
        s @ k @ s, ex[x.nao :, x.nao :] * 0.5, rtol=0, atol=1e-11
    )
    # The projection eigenvalues include the core and all three p components.
    v = np.linalg.cholesky(s)
    e = np.linalg.eigvalsh(v.T @ b @ v)
    np.testing.assert_allclose(e[:-5], 0, atol=1e-11)
    np.testing.assert_allclose(
        e[-5:], -2 * np.array(meta["orbital_Ha"])[::-1], atol=1e-11
    )
    with pytest.raises(ValueError, match="density"):
        aim.gaussians(a, 0.9 * d)


def test_reynolds_and_shell_boundary(cell):
    mol = ce_environment.molecule(cell[4][:8], oxygen_basis="def2-svp")
    a, e, _ = aim.terms(mol, cell, count=8)
    dense, f, _ = aim.terms(mol, cell, count=8, reduce=False)
    assert e == pytest.approx(f, abs=1e-12)
    np.testing.assert_allclose(a, dense, rtol=0, atol=1e-11)
    assert np.linalg.eigvalsh(a[1]).max() < 1e-10
    assert np.linalg.eigvalsh(a[2]).min() > -1e-10
    with pytest.raises(ValueError, match="split"):
        aim.centers(cell, 7)
    with pytest.raises(ValueError, match="bad"):
        aim.centers(cell, 0)
