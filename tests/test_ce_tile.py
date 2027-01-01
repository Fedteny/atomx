"""Independent spinor and packed-map checks for sectorwise Gram transfer."""

import numpy as np
import pytest

from docs.branch_physics import ce_batch, ce_bath, ce_ground, ce_modes, ce_tile


def test_budget_before_allocation():
    assert ce_tile._budget(309, 1054, 480, [12090, 11935, 11935, 11935]) < 5 * 1024**3
    with pytest.raises(MemoryError):
        ce_tile._budget(517, 1054, 480, [33500] * 4)
    with pytest.raises(ValueError, match="TZVP"):
        ce_tile.solve(oxygen_basis="def2-qzvp")


def test_vector_signs_and_diagonals():
    # Construct several unequal sectors, then restore all unrestricted
    # spatial integrals and form the exchange permutations directly.
    labels = np.repeat(np.arange(4), [4, 1, 2, 3])
    x, y = np.tril_indices(len(labels))
    sectors = labels[x] ^ labels[y]
    order = np.lexsort((y, x, labels[y], labels[x], sectors))
    i, j, g = x[order], y[order], sectors[order]
    groups = [slice(g.searchsorted(k), g.searchsorted(k + 1)) for k in range(4)]
    rng = np.random.default_rng(438)
    factors = [rng.normal(size=(11, sl.stop - sl.start)) for sl in groups]
    kernels = ce_tile._assemble(labels, i, j, groups, factors)
    l = np.zeros((44, len(labels), len(labels)))
    for k, sl in enumerate(groups):
        part = l[11 * k : 11 * (k + 1)]
        p, q = i[sl], j[sl]
        part[:, p, q] = part[:, q, p] = factors[k]
    eri = np.einsum("Apq,Ars->pqrs", l, l)
    for k, sl in enumerate(groups):
        p, q = i[sl, None], j[sl, None]
        r, s = p.T, q.T
        w = np.where(p == q, 1.0, np.sqrt(2.0))
        exchange = eri[p, r, q, s] + (1 if k == 0 else -1) * eri[p, s, q, r]
        ref = w * w.T * (2 * eri[p, q, r, s] * (k == 0) - 0.5 * exchange)
        x = rng.normal(size=(len(p), 3))
        for d in (x, x[:, :2], x[:, 1:], x[:, 0]):
            np.testing.assert_allclose(kernels[k] @ d, ref @ d, atol=1e-12, rtol=0)


def test_off_diagonal_against_ao_jk():
    pytest.importorskip("pyscf")
    from pyscf import gto, lib

    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    sites = (signs * [0.88, 0.91, 0.96]) @ ce_modes._AXES
    rng = np.random.default_rng(743)
    with lib.with_omp_threads(1):
        mol = gto.M(atom=[("He", r) for r in sites], basis="def2-svp", verbose=0)
        mf = ce_ground._reference(mol)
        mf.with_df.build()
        c, sc, labels = ce_ground._basis(mol)
        n = len(labels)
        x = rng.normal(size=(7, n, n))
        raw = x + x.transpose(0, 2, 1)
        bath = lib.pack_tril(sc @ (raw * (labels[:, None] == labels)) @ sc.T)
        frame = ce_tile._Frame(mf, (c, sc, labels), bath)
        frame.fock = np.eye(n)
        z = rng.normal(size=(3, n, n))
        d = z + z.transpose(0, 2, 1)
        gauge = ce_batch._gauges()[labels]
        u = gauge[:, None] @ gauge.conj().transpose(0, 2, 1)[None]
        jkb, pol, energy = frame.field(d)
        for i, rho in enumerate(d):
            spin_d = rho[:, :, None, None] * u
            blocks = c @ spin_d.transpose(2, 3, 0, 1) @ c.T
            j, _ = mf.get_jk(dm=blocks[0, 0].real + blocks[1, 1].real)
            _, k = mf.get_jk(dm=blocks.reshape(4, n, n), hermi=0)
            result = -k.reshape(2, 2, n, n)
            result[0, 0] += j
            result[1, 1] += j
            expected = (c.T @ result @ c).transpose(2, 3, 0, 1)
            np.testing.assert_allclose(
                jkb[i, :, :, None, None] * u, expected, atol=2e-11, rtol=0
            )
            dm = 2 * blocks[0, 0].real
            b = bath @ ce_bath._pair(dm)
            p = -lib.unpack_tril(bath.T @ b)
            np.testing.assert_allclose(pol[i], c.T @ p @ c, atol=1e-10, rtol=0)
            np.testing.assert_allclose(energy[i], -0.5 * b @ b, atol=1e-9, rtol=0)
        with pytest.raises(ValueError, match="polarization"):
            ce_tile._Frame(mf, (c, sc, labels), lib.pack_tril(raw))
        with pytest.raises(ValueError, match="ordered"):
            ce_tile._Frame(mf, (c, sc, labels[::-1]), bath)
