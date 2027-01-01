"""Check the noncanonical D2 SCF/attachment map against full AO operators."""

import numpy as np
import pytest

from docs.branch_physics import (
    ce_angles,
    ce_batch,
    ce_bath,
    ce_ground,
    ce_modes,
    ce_relax,
)

pytest.importorskip("pyscf")
from pyscf import gto, lib


def test_direct_and_orbit_sums_match_with_ecps():
    # A small probe basis at the actual B_dir sites, retaining the 14 outer
    # cations and a central ECP. Include p functions to test axis rotations.
    shape = ce_angles.geometry("B_dir")
    cage = shape[4][:8]
    with lib.with_omp_threads(1):
        mol = gto.M(
            atom=[("Na", np.zeros(3)), *[("He", r) for r in cage]],
            unit="Bohr",
            basis=[[0, [1.0, 1.0]], [1, [0.5, 1.0]]],
            charge=1,
            ecp={"Na": "lanl2dz"},
            verbose=0,
        )
        direct, nuclear = ce_ground._hamiltonian(mol, shape, None)
        reduced, other = ce_ground._hamiltonian(mol, shape, ce_ground._basis(mol))
        assert nuclear == other
        np.testing.assert_allclose(reduced, direct, rtol=0, atol=2.0e-12)
    with pytest.raises(ValueError, match="D2"):
        ce_ground._orbits(cage[:-1])
    with pytest.raises(ValueError, match="D2"):
        ce_ground._orbits(cage, np.arange(len(cage)))


@pytest.fixture(scope="module")
def system():
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    pts = (signs * [0.88, 0.91, 0.96]) @ ce_modes._AXES
    with lib.with_omp_threads(1):
        mol = gto.M(atom=[("He", r) for r in pts], basis="def2-svp", verbose=0)
        mf = ce_ground._reference(mol)
        mf.kernel()
        assert mf.converged
        mf, labels, _ = ce_modes.canonical(mf)
        active = mf.mo_coeff[:, 4:16]
        # The stationary exterior vanishes at this reference. An explicit
        # Hessian still contributes to all three independent attachments.
        c, sc, sym = ce_ground._basis(mol)
        rng = np.random.default_rng(55)
        x = rng.normal(size=(3, len(c), len(c)))
        x = (x + x.transpose(0, 2, 1)) * (sym[:, None] == sym) * 0.002
        bath = lib.pack_tril(sc @ x @ sc.T)
        bath.flags.writeable = False
        frame = ce_ground._Frame(mf, (c, sc, sym), bath)
        gas = mf.copy()
        mf.ce_fixed_bath = True
        mf.ce_bath_radius = 0.75
        mf.ce_bath_coords = mol.atom_coords().copy()
        dm = mf.make_rdm1()
        ce_ground._snapshot(mf, bath, dm, *mf.get_jk(dm=dm), frame)
        yield gas, mf, active, bath, labels[4:16]


def test_scalar_coulomb_exchange_and_dipoles(system):
    _, mf, _, bath, _ = system
    frame = mf.ce_ground.frame
    # In this basis the occupied projector is neither diagonal nor a
    # leading principal block. Probe off-diagonal same-irrep coherences.
    assert np.linalg.norm(np.tril(frame.p0, -1)) > 1.0e-3
    n = len(frame.labels)
    z = np.random.default_rng(6).normal(size=(n, n))
    d = (z + z.T) * (~frame.off)
    density = frame.c @ d @ frame.c.T
    j, k = mf.get_jk(dm=density)
    b = lib.unpack_tril(bath.T @ (bath @ ce_bath._pair(density)))
    np.testing.assert_allclose(
        frame.scalar(density), j - 0.5 * k - b, atol=1.0e-11, rtol=0
    )
    with pytest.raises(ValueError, match="D2"):
        frame.scalar(frame.c @ (z + z.T) @ frame.c.T)


def test_shared_map_matches_independent_spinor_relaxations(system, monkeypatch):
    gas, mf, active, bath, labels = system
    # The spectral pair selection has its own tests. Supply three orthogonal
    # non-collinear Kramers frames to both solvers in the same orbital gauge.
    x = np.linalg.qr(np.random.default_rng(36).normal(size=(12, 3)))[0]
    gauges = ce_batch._gauges()[labels]
    pairs = [(v[:, None, None] * gauges).transpose(1, 0, 2).reshape(-1, 2) for v in x.T]
    monkeypatch.setattr(ce_relax, "_pairs", lambda *_: pairs)
    args = gas, mf, active, active, None, None, None
    expected, ref = ce_relax.shifts(*args, bath=bath)
    actual, rows = ce_ground.shifts(*args, bath=bath)
    assert np.linalg.norm(expected) > 1.0e-7
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1.0e-11)
    for a, b in zip(rows["cluster"], ref["cluster"], strict=True):
        assert a["gradient_Ha"] < 1.0e-7 and a["cycles"] == b["cycles"]
        for name in ("gap_Ha", "frozen_Ha", "relaxation_Ha", "relaxed_bath_Ha"):
            assert a[name] == pytest.approx(b[name], abs=1.0e-10, rel=0)
    with pytest.raises(ValueError, match="bath"):
        ce_ground.shifts(*args, bath=bath.copy())


def test_operator_view_rejects_changed_reference(system):
    _, mf, _, _, _ = system
    view = ce_ground._view(mf)
    np.testing.assert_allclose(view.get_fock(), mf.get_fock(), rtol=0, atol=1.0e-12)
    with pytest.raises(ValueError, match="density"):
        view.get_jk(dm=mf.make_rdm1() * 0.5)
    changed = mf.copy()
    changed.mo_energy = changed.mo_energy + 0.1
    with pytest.raises(ValueError, match="reference"):
        ce_ground._view(changed)


def test_packed_maps_against_full_permutation(system):
    """Exercise all four signed sectors and every surviving column count."""
    _, mf, _, _, _ = system
    frame = mf.ce_ground.frame
    rng = np.random.default_rng(209)
    n = len(frame.labels)
    index = np.empty((n, n), dtype=np.int32)
    grams = []
    for region in frame.groups:
        i, j = frame.i[region], frame.j[region]
        index[i, j] = index[j, i] = np.arange(len(i))
        u = rng.normal(size=(12, len(i)))
        grams.append(u.T @ u)
    for k, region in enumerate(frame.groups):
        i, j = frame.i[region], frame.j[region]
        w = abs(frame.weights[region])
        sign = 1 if k == 0 else -1
        packed = ce_ground._PackedMap(i, j, w, sign, index, frame.labels, tuple(grams))
        dense = -ce_batch._exchange(
            i, j, w / np.sqrt(2.0), sign, index, frame.labels, tuple(grams)
        )
        if k == 0:
            dense += 2 * w[:, None] * grams[0] * w[None, :]
        assert packed.data.size == len(i) * (len(i) + 1) // 2
        x = rng.normal(size=(len(i), 3))
        for a in (x, x[:, :2], x[:, 1:], x[:, 1:2], x[:, 0]):
            np.testing.assert_allclose(packed @ a, dense @ a, rtol=0, atol=2.0e-12)
        with pytest.raises(ValueError, match="packed"):
            packed @ x[:-1]
