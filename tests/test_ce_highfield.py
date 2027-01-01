"""Compare the real D2 factorization with a full AO contraction at a trial density."""

import numpy as np
import pytest

from docs.branch_physics import ce_highfield as high


def test_memory_preflight():
    assert 16 * 1024**3 < high.budget(789, 1606, 480) < 18 * 1024**3
    for n, m, k in [(1077, 1606, 480), (789, 1700, 480), (799, 1610, 1000)]:
        with pytest.raises(MemoryError):
            high.budget(n, m, k)


def test_occupied_factorization():
    pytest.importorskip("pyscf")
    from pyscf import gto, lib

    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0", charge=-2, basis="cc-pvdz", verbose=0)
        ref = high.ce_ground._reference(mol)
        ref.with_df.build()
        c, sc, g = high.ce_ground._basis(mol)
        factors = high.Factors(ref, (c, sc, g))
        # Mix coordinates in each block and leave one sector unoccupied.
        rng = np.random.default_rng(17)
        u = np.column_stack(
            [
                c[:, g == a]
                @ np.linalg.qr(rng.normal(size=((g == a).sum(),) * 2))[0][:, :n]
                for a, n in enumerate((3, 1, 1, 0))
            ]
        )
        dm = 2 * u @ u.T
        j, k = ref.get_jk(dm=dm)
        np.testing.assert_allclose(
            factors.scalar(dm, 10), j - 0.5 * k, atol=1e-11, rtol=0
        )
        with pytest.raises(ValueError, match="idempotent"):
            factors.scalar(dm * 0.98, 10)
        with pytest.raises(ValueError, match="count"):
            factors.scalar(dm, 8)
        mixed = u[:, 0] + c[:, g == 3][:, 0]
        with pytest.raises(ValueError, match="D2"):
            factors.scalar(dm + np.outer(mixed, mixed), 12)
        with pytest.raises(ValueError, match="ordered"):
            high.Factors(ref, (c, sc, g[::-1]))


def test_scalar_host_and_ghost():
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        _, host, ghost, row = high.solve("def2-svp", high.ce_oxygen.AUX)
        assert row["host"]["dipole_residual"] < 1e-10
        for name, ne in (("host", 106), ("ghost", 26)):
            r = row[name]
            assert r["electrons"] == ne and r["gradient_Ha"] < 1e-10
            assert max(r["fock_error_Ha"], r["energy_error_Ha"]) < 1e-8
        assert np.shares_memory(host.with_df._cderi, ghost.with_df._cderi)
        assert not ghost.with_df._cderi.flags.writeable
        with pytest.raises(ValueError, match="different scalar density"):
            host.get_jk(dm=ghost.make_rdm1())
        ghost.mo_coeff = ghost.mo_coeff.copy()
        ghost.mo_coeff[0, 0] += 0.01
        with pytest.raises(ValueError, match="stationary"):
            ghost.get_fock()
