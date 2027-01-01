"""Exact D2 Cholesky factors, residual coordinates and host-only operators."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.linalg import block_diag

from docs.branch_physics import ce_field_fast as fast


def test_triangular_and_commutator_coordinates():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 3, 5))
    l = np.tril(rng.normal(size=(3, 3)))
    r = np.tril(rng.normal(size=(5, 5)))
    np.testing.assert_allclose(
        fast._triangular(x, l, r).transpose(1, 0, 2), l @ x @ r.T, atol=1e-13, rtol=0
    )
    parts = [slice(0, 3), slice(3, 5), slice(5, 6), slice(6, 9)]

    def symmetric():
        a = block_diag(*(rng.normal(size=(n, n)) for n in (3, 2, 1, 3)))
        return a + a.T

    u = np.linalg.qr(rng.normal(size=(9, 9)))[0]
    compressed = []
    original = []
    for _ in range(5):
        d, f = symmetric(), symmetric()
        compressed.append(fast._residual(f, d, parts))
        original.append((u.T @ (f @ d - d @ f) @ u).ravel())
    a, b = map(np.array, (compressed, original))
    np.testing.assert_allclose(a @ a.T, b @ b.T, rtol=1e-12, atol=1e-12)


def test_invalid_external_terms():
    c = np.eye(4)
    z = c.copy()
    z[1, 0] = z[0, 1] = 0.01
    for v in [z, z.astype(complex), c[:3], c * np.nan, np.tril(z)]:
        with pytest.raises(ValueError):
            fast._potential(c, np.arange(4), v)
    for args in ({"extra_nuclear": np.inf}, {"workers": 4}, {"workers": True}):
        with pytest.raises(ValueError):
            fast.solve("def2-svp", fast.ce_oxygen.AUX, **args)
    with pytest.raises(ValueError, match="empty"):
        fast.solve_fields("def2-svp", fast.ce_oxygen.AUX, shape=None, fields=[])


def test_all_factor_entries_against_dense_and_jk():
    pytest.importorskip("pyscf")
    from pyscf import gto, lib

    with lib.with_omp_threads(1), ThreadPoolExecutor(max_workers=2) as pool:
        mol = gto.M(atom="O 0 0 0", charge=-2, basis="cc-pvdz", verbose=0)
        ref = fast.ce_ground._reference(mol)
        ref.with_df.build()
        frame = fast.ce_ground._basis(mol)
        c, sc, labels = frame
        factors = fast.Factors(ref, frame, pool)
        dense = fast.ce_highfield.Factors(ref, frame)
        for k, z in dense.blocks.items():
            np.testing.assert_allclose(
                factors.blocks[k], z.transpose(1, 0, 2), rtol=0, atol=1e-12
            )
        rng = np.random.default_rng(77)
        u = np.column_stack(
            [
                c[:, labels == a]
                @ np.linalg.qr(rng.normal(size=((labels == a).sum(),) * 2))[0][:, :n]
                for a, n in enumerate((3, 1, 1, 0))
            ]
        )
        dm = 2 * u @ u.T
        j, k = ref.get_jk(dm=dm)
        np.testing.assert_allclose(
            factors.scalar(dm, 10), j - 0.5 * k, atol=1e-11, rtol=0
        )
        bad = dm.copy()
        bad[1, 0] += 0.01
        for trial in [bad, dm.astype(complex), dm * 0.9]:
            with pytest.raises(ValueError):
                factors.scalar(trial, 10)
        with pytest.raises(ValueError, match="count"):
            factors.scalar(dm, 8)
        with pytest.raises(ValueError, match="gauge"):
            fast.Factors(ref, (-c, -sc, labels), pool)


def test_fields_reuse_only_matching_operators():
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1):
        shape = fast.ce_angles.geometry("B_dir")
        basis, aux = "def2-svp", fast.ce_oxygen.AUX
        mol = fast.ce_environment.molecule(shape[4][:8], oxygen_basis=basis)
        # A uniform one-body scalar in a nonorthogonal AO basis shifts
        # every electron by delta while leaving occupied projectors fixed.
        delta = 0.002
        v = delta * mol.intor_symmetric("int1e_ovlp")
        a, b = fast.solve_fields(
            basis, aux, shape=shape, fields=[(None, 0.0), (v, 0.07)], workers=2
        )
        assert a[0] is b[0] and a[2] is b[2] and a[1] is not b[1]
        assert a[1].with_df._cderi is b[2].with_df._cderi
        assert not a[1].with_df._cderi.flags.writeable
        np.testing.assert_allclose(
            a[1].make_rdm1(), b[1].make_rdm1(), rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            b[1].get_fock() - a[1].get_fock(), v, rtol=0, atol=1e-10
        )
        assert abs(b[1].e_tot - a[1].e_tot - 106 * delta - 0.07) < 1e-10
        assert a[3]["wall_s"] < b[3]["wall_s"]
        _, host, ghost, old = fast.ce_highfield.solve(basis, aux)
        for ref, k, got in ((host, "host", a[1]), (ghost, "ghost", a[2])):
            np.testing.assert_allclose(
                ref.make_rdm1(), got.make_rdm1(), atol=1e-10, rtol=0
            )
            assert old[k]["cycles"] == a[3][k]["cycles"]
            assert abs(ref.e_tot - got.e_tot) < 1e-10
            assert a[3][k]["gradient_Ha"] < 1.0e-10
