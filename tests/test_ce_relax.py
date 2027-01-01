"""Tests for the constrained, one-electron attachment functional."""

import numpy as np
import pytest
from scipy.linalg import block_diag, expm

from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from docs.branch_physics import ce, ce_project
from docs.branch_physics import ce_relax as relax

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf


@pytest.fixture(scope="module")
def reference():
    with lib.with_omp_threads(1):
        mol = gto.M(atom="H 0 0 0; F 0 0 0.91", basis="def2-svp", verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis="weigend").run(conv_tol=1e-11)
        yield mf


def _random_pair(frame):
    rng = np.random.default_rng(73)
    real, imag = rng.normal(size=(2, 2, frame.active.shape[1]))
    a, b = (real + 1j * imag) @ frame.active.T
    pair = np.column_stack([np.r_[a, b], np.r_[-b.conj(), a.conj()]])
    return pair / np.linalg.norm(pair[:, 0])


def test_exchange_and_bath_against_four_indices(reference):
    mf = reference.copy()
    v = mf.mo_coeff[:, mf.mo_occ == 0]
    n = mf.mol.nao
    rng = np.random.default_rng(23)
    bath = rng.normal(size=(5, n * (n + 1) // 2)) * 0.01
    with pytest.raises(ValueError, match="bath"):
        relax._Frame(mf, v, bath)
    mf.ce_fixed_bath = True
    with pytest.raises(ValueError, match="bath"):
        relax._Frame(mf, v, None)
    frame = relax._Frame(mf, v, bath)
    pair = _random_pair(frame)
    valence = pair @ pair.conj().T / 2
    # Exercise a general spin-off-diagonal density with finite core response.
    a, b = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    rot = expm(0.01 * relax._kramers(a - a.conj().T, b + b.T))
    delta = rot @ frame.p0 @ rot.conj().T - frame.p0
    d = delta + valence
    g, field, pol = frame.field(d)
    c = mf.mo_coeff
    eri = ao2mo.restore(1, mf.with_df.ao2mo(c), n)
    spin = d.reshape(2, n, 2, n)
    charge = np.trace(spin, axis1=0, axis2=2).real
    j = np.einsum("ijkl,lk->ij", eri, charge)
    k = np.einsum("iklj,akbl->aibj", eri, spin).reshape(2 * n, 2 * n)
    np.testing.assert_allclose(g, block_diag(j, j) - k, atol=1e-12, rtol=0)
    modes = c.T @ lib.unpack_tril(bath) @ c
    u = np.einsum("xij,ji->x", modes, charge)
    expected = -np.einsum("x,xij->ij", u, modes)
    np.testing.assert_allclose(field, block_diag(expected, expected), atol=1e-13)
    assert pol == pytest.approx(-u @ u / 2, abs=1e-13)


def test_kramers_pair_rotation_invariance(reference):
    mf = reference
    frame = relax._Frame(mf, mf.mo_coeff[:, mf.mo_occ == 0], None)
    pair = _random_pair(frame)
    change, report = relax._solve(frame, pair)
    assert change < 0 and report["exclusion"] < 1e-10 and report["gradient_Ha"] < 1e-7
    mixed = pair @ np.array([[1, 1j], [1j, 1]]) / np.sqrt(2.0)
    assert relax._solve(frame, mixed)[0] == pytest.approx(change, abs=1e-11)
    bad = pair.copy()
    bad[:, 1] = bad[:, 0]
    with pytest.raises(ValueError, match="Kramers"):
        relax._solve(frame, bad)


def test_no_one_electron_ghost_interaction(reference):
    frame = relax._Frame(reference, reference.mo_coeff[:, reference.mo_occ == 0], None)
    pair = _random_pair(frame)
    # Model factors only within the virtual block. No core response, but a
    # spurious ensemble valence-valence interaction would have finite energy.
    frame.df[:, :, : frame.nocc] = 0
    frame.df[:, : frame.nocc, :] = 0
    valence = pair @ pair.conj().T / 2
    assert np.vdot(valence, frame.field(valence)[0]).real > 0.01
    assert abs(relax._solve(frame, pair)[0]) < 1e-12
    frame.df[:] = 0
    frame.bath = 0.1 * np.eye(frame.df.shape[1]).reshape(1, -1)
    assert relax._solve(frame, pair)[0] == pytest.approx(-0.005, abs=1e-12)


def test_variational_gradient_in_the_exclusion_space(reference):
    mf = reference.copy()
    mf.ce_fixed_bath = True
    n = mf.mol.nao
    rng = np.random.default_rng(912)
    bath = 0.04 * rng.normal(size=(9, n * (n + 1) // 2))
    frame = relax._Frame(mf, mf.mo_coeff[:, mf.mo_occ == 0], bath)
    pair = _random_pair(frame)
    valence = pair @ pair.conj().T / 2
    q = np.eye(2 * n) - 2 * valence
    a, b = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    k = q @ relax._kramers(a - a.conj().T, b + b.T) @ q
    k /= np.linalg.norm(k)
    gv = frame.field(valence)[0]

    def evaluate(t):
        u = expm(t * k)
        core = u @ frame.p0 @ u.conj().T
        energy, f, *_ = relax._variation(frame, core - frame.p0, valence, gv)
        return energy, np.vdot(k @ core - core @ k, f).real

    t, h = 0.2, 1e-5
    numerical = (evaluate(t + h)[0] - evaluate(t - h)[0]) / (2 * h)
    assert evaluate(t)[1] == pytest.approx(numerical, abs=1e-8)


def test_doublet_conversion_and_degeneracy(reference):
    bsp = prepare_bspline_data(make_knots(20, 5, 0.01, 15), 20, 5)
    orbs = {
        k: (np.full(20, s), np.zeros(20))
        for k, s in zip(ce.KEYS, [-1, 1, -1, 1], strict=True)
    }
    rng = np.random.default_rng(171)
    matrix = rng.normal(size=(12, 12)) * 0.001
    op = matrix + matrix.T + np.diag(np.repeat([0.0, 0.2], [7, 5]))
    h = ce_project.lift(op, orbs, bsp) + np.diag(
        np.repeat([0.0, 0.01, -0.007, 0.004], [6, 8, 4, 6])
    )
    pairs = relax._pairs(orbs, bsp, h)
    c = np.linalg.eigh(h)[1]
    for p, i in zip(pairs, (0, 14, 16), strict=True):
        left = p.conj().T @ block_diag(op, op) @ p
        v = c[:, i : i + 2]
        np.testing.assert_allclose(
            left, v.conj().T @ ce_project.lift(op, orbs, bsp) @ v, atol=1e-13
        )
    # Identical DF references in different canonical orbital coordinates.
    # Use twelve virtual orbitals as a synthetic active frame.
    mf = reference.copy()
    active = mf.mo_coeff[:, mf.mo_occ == 0][:, :12]
    order = rng.permutation(mf.mol.nao)
    mf.mo_coeff = mf.mo_coeff[:, order] * rng.choice([-1.0, 1.0], size=len(order))
    mf.mo_energy = mf.mo_energy[order]
    mf.mo_occ = mf.mo_occ[order]
    delta, report = relax.shifts(reference, mf, active, active, orbs, bsp, h)
    np.testing.assert_allclose(delta, 0, atol=1e-11, rtol=0)
    assert len(report["gas"]) == len(report["cluster"]) == 3
    with pytest.raises(ValueError, match="isolated"):
        relax._pairs(orbs, bsp, np.eye(24))
