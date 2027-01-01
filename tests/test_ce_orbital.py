"""Independent determinant expansions for variable holes, spectators and dipoles."""

from copy import copy

import numpy as np
import pytest

from docs.branch_physics import ce_coherent, ce_orbital

pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, gto, lib, scf


@pytest.fixture(scope="module")
def h8():
    with lib.with_omp_threads(1):
        mol = gto.M(
            atom="H 0 0 0; H 0 .04 .69; H 2 0 0; H 2.1 .73 .03; "
            "H .3 2 .1; H .1 2 .79; H 2 2 0; H 2.8 2 .16",
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol).density_fit(auxbasis="weigend")
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        yield mf


def _args(h8, responsive):
    mf = copy(h8)
    occ, vir = mf.mo_coeff[:, :4], mf.mo_coeff[:, 4:]
    density = np.fliplr(np.eye(4)) @ np.diag([1.0, 0.15, 0.08, 0.01])
    bath = None
    if responsive:
        mf.ce_fixed_bath = True
        z = np.random.default_rng(982).normal(size=(4, 8, 8))
        bath = lib.pack_tril(0.004 * (z + z.transpose(0, 2, 1)))
    return mf, occ, vir, density, bath


def _fci(mf, model, bath):
    """Expand each singlet in all 70 x 70 alpha/beta determinant products.

    Direct column replacement fixes all permutation signs, including for
    singly promoted CSFs differing by just a hole or a particle. The ground
    is the original closed shell. The references in the optimized CSFs
    rotate along with their excited determinants.
    """
    c = mf.mo_coeff
    strings = fci.cistring.gen_occslst(range(8), 4)
    transform = c.T @ mf.get_ovlp()
    h = c.T @ mf.get_hcore() @ c
    eri = ao2mo.kernel(mf.with_df.get_eri(), c, compact=False).reshape((8,) * 4)
    op = fci.direct_spin1
    ham = op.absorb_h1e(h, eri, 8, 8, 0.5)
    position = c.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ c
    field = c.T @ lib.unpack_tril(bath) @ c if bath is not None else np.zeros((1, 8, 8))

    def det(frame):
        return np.linalg.det((transform @ frame)[strings])

    ground = np.outer(det(model.o), det(model.o))
    e0 = op.energy(h, eri, ground, 8, 8)
    dm0 = op.make_rdm1(ground, 8, 8)

    def singlet(x):
        o, a, _, _ = model.unpack(x)
        state = np.zeros(70)
        for j in range(a.shape[1]):
            for i in range(a.shape[0]):
                frame = o.copy()
                frame[:, i] = model.p[:, j]
                state += a[i, j] * det(frame)
        u = np.outer(det(o), state)
        return (u + u.T) / np.sqrt(2.0)

    initial = singlet(model.initial)

    def value(x):
        state = singlet(x)
        assert abs(np.vdot(ground, state)) < 1e-12
        assert abs(np.vdot(state, state) - 1) < 1e-12
        e = np.vdot(state, op.contract_2e(ham, state, 8, 8)) - e0
        mu = np.einsum("aij,ji->a", position, op.trans_rdm1(ground, state, 8, 8))
        source = np.einsum("aij,ji->a", field, op.make_rdm1(state, 8, 8) - dm0)
        return e - 0.5 * source @ source, np.vdot(initial, state), mu

    return value


@pytest.mark.parametrize("responsive", [False, True])
def test_signed_cross_promotions_and_joint_derivatives(h8, responsive):
    mf, occ, vir, d, bath = _args(h8, responsive)
    model = ce_orbital._Chart(mf, occ, vir, d, bath, 3)
    oracle = _fci(mf, model, bath)
    x = model.initial + np.random.default_rng(171).normal(0, 0.12, len(model.initial))
    e, g = model.value(x)
    overlap, mu = model.observe(x)
    ref, expected, dipole = oracle(x)
    assert abs(ref - e) < 1e-11
    assert abs(overlap - expected) < 1e-11
    np.testing.assert_allclose(mu, dipole, atol=1e-11, rtol=0)
    step = 2e-5
    numeric = [
        (oracle(x + v)[0] - oracle(x - v)[0]) / (2 * step)
        for v in step * np.eye(len(x))
    ]
    np.testing.assert_allclose(g, numeric, atol=1e-8, rtol=0)


@pytest.mark.parametrize("k", [2, 3])
def test_stationary_joint_energy_hessian_and_phase(h8, k):
    mf, occ, vir, d, bath = _args(h8, True)
    fixed = ce_coherent.evaluate(
        mf, occ, vir, d, bath=bath, pairs=k, optimize_coefficients=True
    )
    result = ce_orbital.evaluate(mf, occ, vir, d, bath=bath, pairs=k)
    assert result["initial_Ha"] == pytest.approx(fixed["initial_Ha"], abs=1e-12, rel=0)
    assert result["relaxed_Ha"] < fixed["relaxed_Ha"]
    assert result["gradient_Ha"] < 1e-7 and result["coefficient_gradient_Ha"] < 1e-8
    assert result["min_fidelity"] > 0.5
    assert result["metric_residual"] < 1e-9
    model = ce_orbital._Chart(mf, occ, vir, d, bath, k)
    root, _ = ce_orbital._stationary(model)
    step = 2e-5
    hessian = np.column_stack(
        [
            (model.value(root + v)[1] - model.value(root - v)[1]) / (2 * step)
            for v in step * np.eye(len(root))
        ]
    )
    np.testing.assert_allclose(hessian, hessian.T, atol=2e-8, rtol=0)
    assert np.linalg.eigvalsh(hessian)[0] > 0
    oracle = _fci(mf, model, bath)
    energy, overlap, dipole = oracle(root)
    assert result["relaxed_Ha"] == pytest.approx(energy, abs=1e-11, rel=0)
    assert result["initial_final_overlap"] == pytest.approx(overlap, abs=1e-11, rel=0)
    np.testing.assert_allclose(
        dipole, result["transition_dipole_au"], atol=1e-11, rtol=0
    )
    flip = ce_orbital.evaluate(mf, occ, vir, -d, bath=bath, pairs=k)
    np.testing.assert_allclose(
        flip["transition_dipole_au"],
        -np.array(result["transition_dipole_au"]),
        atol=1e-7,
        rtol=0,
    )


def test_invalid_anchor_and_wrong_environment(h8):
    mf, occ, vir, d, bath = _args(h8, True)
    with pytest.raises(ValueError, match="bath"):
        ce_orbital.evaluate(mf, occ, vir, d)
    with pytest.raises(ValueError, match="anchor"):
        ce_orbital.evaluate(mf, occ, vir, np.diag([1.0, 1.0, 0.1, 0.01]), bath=bath)


def test_whole_degenerate_particle_subspace_and_branch(h8):
    mf, occ, vir, _, bath = _args(h8, True)
    d = np.fliplr(np.eye(4)) @ np.diag([1.0, 0.1, 0.1, 0.01])
    with pytest.raises(ValueError, match="truncation"):
        ce_orbital.evaluate(mf, occ, vir, d, bath=bath, pairs=2)
    rng = np.random.default_rng(173)
    a, b = (np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(2))
    ref = ce_orbital.evaluate(mf, occ, vir, d, bath=bath)
    rotated = ce_orbital.evaluate(mf, occ @ a, vir @ b, a.T @ d @ b, bath=bath)
    assert ref["relaxed_Ha"] == pytest.approx(rotated["relaxed_Ha"], abs=1e-11, rel=0)
    np.testing.assert_allclose(
        ref["transition_dipole_au"], rotated["transition_dipole_au"], atol=1e-7, rtol=0
    )
    model = ce_orbital._Chart(mf, occ, vir, d, bath, 3)
    model.initial[-1] += 100.0
    with pytest.raises(ArithmeticError, match="branch"):
        ce_orbital._stationary(model)
