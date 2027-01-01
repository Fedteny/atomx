"""Independent six-electron, 400-determinant checks of coherent NTO relaxation."""

from copy import copy

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from docs.branch_physics import ce_coherent, ce_singlet

pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, gto, lib, scf


@pytest.fixture(scope="module")
def h6():
    with lib.with_omp_threads(1):
        mol = gto.M(
            atom="H 0 0 0; H 0 .04 .69; H 2 0 0; H 2.1 .73 .03; H .3 2 .1; H .1 2 .79",
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol).density_fit(auxbasis="weigend")
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        yield mf


def _coordinates():
    rng = np.random.default_rng(667)
    u, v = (np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2))
    return u, v


def _determinants(mf, field, weights, *, optimize=False):
    """Optimize the one common spectator angle via a full determinant expansion."""
    n = mf.mol.nao
    assert n == mf.mol.nelectron == 6
    mo = mf.mo_coeff
    u, v = _coordinates()
    occ = np.vstack((u, np.zeros((3, 3))))
    vir = np.vstack((np.zeros((3, 3)), v))
    strings = fci.cistring.gen_occslst(range(n), 3)
    eri = ao2mo.kernel(mf.with_df.get_eri(), mo, compact=False).reshape((n,) * 4)
    h = mo.T @ mf.get_hcore() @ mo
    addr, matrix = fci.direct_spin1.pspace(h, eri, n, n, np=400)
    assert len(addr) == 400
    response = mo.T @ field @ mo
    position = mo.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ mo

    def determinant(m):
        return np.linalg.det(m[strings])

    ground = np.outer(determinant(occ), determinant(occ))

    def energy(ci):
        vec = ci.ravel()[addr]
        return vec @ matrix @ vec

    def dipole(ci):
        t = fci.direct_spin1.trans_rdm1(ground, ci, n, n)
        return np.einsum("aij,ji->a", position, t)

    dg = fci.direct_spin1.make_rdm1(ground, n, n)
    eg = energy(ground)

    def polarization(ci):
        dm = fci.direct_spin1.make_rdm1(ci, n, n)
        z = np.einsum("aij,ji->a", response, dm - dg)
        return -0.5 * (z @ z)

    def states(theta):
        closed = occ.copy()
        closed[:, 2] = np.cos(theta) * occ[:, 2] + np.sin(theta) * vir[:, 2]
        a = determinant(closed)
        for i in range(2):
            excited = closed.copy()
            excited[:, i] = vir[:, i]
            b = determinant(excited)
            yield (np.outer(a, b) + np.outer(b, a)) / np.sqrt(2)

    def mix(theta):
        return sum(c * x for c, x in zip(weights, states(theta), strict=True))

    def objective(theta):
        ci = mix(theta)
        return energy(ci) - eg + polarization(ci)

    if optimize:

        def state(x):
            theta, angle = x
            a, b = states(theta)
            return np.cos(angle) * a + np.sin(angle) * b

        def joint(x):
            ci = state(x)
            return energy(ci) - eg + polarization(ci)

        x0 = np.array([0.0, np.arctan2(weights[1], weights[0])])
        result = minimize(
            joint, x0, method="BFGS", jac="3-point", options={"gtol": 2e-9}
        )
        assert np.linalg.norm(result.jac) < 1e-7
        x = result.x
        mu = dipole(state(x))
        step = 2e-4
        axes = np.eye(2) * step
        hessian = np.array(
            [
                [
                    (
                        joint(x + i + j)
                        - joint(x + i - j)
                        - joint(x - i + j)
                        + joint(x - i - j)
                    )
                    / (4 * step**2)
                    for i in axes
                ]
                for j in axes
            ]
        )
        return dict(
            relaxed_Ha=result.fun,
            relaxed_bath_Ha=polarization(state(x)),
            oscillator_strength=(2 / 3) * result.fun * (mu @ mu),
            amplitudes=[np.cos(x[1]), -np.sin(x[1])],
            fidelity=np.cos(x[1] - x0[1]) ** 2,
            initial_final_overlap=np.vdot(state(x0), state(x)),
            transition_dipole_au=mu,
        ), hessian

    result = minimize_scalar(
        objective,
        bounds=(-np.pi / 2, np.pi / 2),
        method="bounded",
        options={"xatol": 1e-11},
    )
    assert result.success
    initial = mix(0)
    relaxed = mix(result.x)
    for ci in (initial, relaxed):
        assert np.linalg.norm(ci) == pytest.approx(1.0)
        assert abs(np.vdot(ground, ci)) < 1e-14
        assert fci.spin_op.spin_square0(ci, n, n)[0] == pytest.approx(0, abs=1e-12)
    step = 1e-4
    curvature = (
        objective(result.x + step) - 2 * result.fun + objective(result.x - step)
    ) / step**2
    assert curvature > 0.1
    diagonal = sum(c * c * energy(ci) for c, ci in zip(weights, states(0), strict=True))
    incoherent = sum(
        c * c * np.linalg.norm(dipole(ci)) ** 2
        for c, ci in zip(weights, states(result.x), strict=True)
    )
    f = (2 / 3) * result.fun * np.linalg.norm(dipole(relaxed)) ** 2
    return dict(
        initial_Ha=objective(0),
        frozen_Ha=energy(initial) - eg,
        off_diagonal_Ha=energy(initial) - diagonal,
        initial_bath_Ha=polarization(initial),
        relaxed_Ha=result.fun,
        relaxed_bath_Ha=polarization(relaxed),
        spectator_overlap=np.cos(result.x) ** 2,
        frozen_transition_dipole_au=dipole(initial),
        transition_dipole_au=dipole(relaxed),
        oscillator_strength=f,
        interference_f=f - (2 / 3) * result.fun * incoherent,
    )


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("responsive", [False, True])
def test_independent_singlet_interference_and_relaxation(h6, sign, responsive):
    mf = copy(h6)
    occ, vir = mf.mo_coeff[:, :3], mf.mo_coeff[:, 3:]
    u, v = _coordinates()
    weights = np.array([0.8, sign * 0.6])
    transition = u @ np.diag([*weights, 0.2]) @ v.T
    field = np.zeros((1, 6, 6))
    if responsive:
        mf.ce_fixed_bath = True
        m = np.random.default_rng(372).normal(size=(5, 6, 6))
        field = 0.016 * (m + m.swapaxes(1, 2))
    bath = lib.pack_tril(field) if responsive else None
    ref = _determinants(mf, field, weights)
    actual = ce_coherent.evaluate(
        mf, occ, vir, transition, bath=bath, compare_clamped=True
    )
    assert actual["retained_fraction"] == pytest.approx(1 / 1.04)
    assert actual["stability"]["status"] == "positive definite"
    assert actual["stability"]["dimension"] == 1
    assert actual["gradient_Ha"] < 1e-7 and actual["exclusion"] < 1e-9
    assert abs(actual["off_diagonal_Ha"]) > 1e-5
    assert abs(actual["interference_f"]) > 1e-5
    assert actual["spectator_overlap"] < 0.999999
    for key, value in ref.items():
        tol = (
            1e-11
            if key
            in {
                "frozen_Ha",
                "off_diagonal_Ha",
                "initial_Ha",
                "initial_bath_Ha",
                "relaxed_Ha",
                "frozen_transition_dipole_au",
            }
            else 1e-8
        )
        np.testing.assert_allclose(actual[key], value, atol=tol, rtol=0, err_msg=key)
    if responsive:
        assert actual["relaxed_Ha"] < actual["clamped"]["relaxed_Ha"]
        assert actual["clamped"]["relaxed_bath_Ha"] == 0


def test_single_pair_identity_with_frozen_and_responsive_bath(h6):
    mf = copy(h6)
    mf.ce_fixed_bath = True
    bath = np.random.default_rng(596).normal(scale=0.014, size=(3, 21))
    occ, vir = mf.mo_coeff[:, :3], mf.mo_coeff[:, 3:]
    u, v = _coordinates()
    d = u @ np.diag([0.8, -0.6, 0.2]) @ v.T
    kwargs = dict(bath=bath, compare_clamped=True)
    single = ce_singlet.evaluate(mf, occ, vir, d, **kwargs)
    joint = ce_coherent.evaluate(mf, occ, vir, d, pairs=1, **kwargs)
    for ref, row in [(single, joint), (single["clamped"], joint["clamped"])]:
        assert row["off_diagonal_Ha"] == pytest.approx(0, abs=1e-15)
        assert row["interference_f"] == pytest.approx(0, abs=1e-15)
        assert row["stability"]["dimension"] == 4
        for key in (
            "leading_fraction",
            "frozen_Ha",
            "initial_Ha",
            "initial_bath_Ha",
            "relaxed_Ha",
            "relaxed_bath_Ha",
            "spectator_overlap",
            "oscillator_strength",
        ):
            assert row[key] == pytest.approx(ref[key], abs=5e-10, rel=0)


@pytest.mark.parametrize("strengths", [(1.0, -0.5, 0.2), (1.0, -1.0, 0.2)])
def test_signed_rotation_and_degenerate_block(h6, strengths):
    occ, vir = h6.mo_coeff[:, :3], h6.mo_coeff[:, 3:]
    u, v = _coordinates()
    d = np.diag(strengths)
    result = ce_coherent.evaluate(h6, occ, vir, d)
    rotated = ce_coherent.evaluate(h6, occ @ u, vir @ v, -3 * u.T @ d @ v)
    assert rotated["transition_dipole_au"] == pytest.approx(
        -np.asarray(result["transition_dipole_au"]), abs=1e-10, rel=0
    )
    for key in (
        "retained_fraction",
        "frozen_Ha",
        "initial_Ha",
        "relaxed_Ha",
        "oscillator_strength",
        "spectator_overlap",
    ):
        assert rotated[key] == pytest.approx(result[key], abs=1e-10, rel=0)
    if strengths[1] == -1:
        assert result["interference_f"] is None
        assert result["off_diagonal_Ha"] is None
        with pytest.raises(ValueError, match="boundary"):
            ce_coherent.evaluate(h6, occ, vir, d, pairs=1)


def test_zero_spectators_and_invalid_states(h6):
    occ, vir = h6.mo_coeff[:, :3], h6.mo_coeff[:, 3:]
    d = np.diag([1.0, -0.7, 0.2])
    full = ce_coherent.evaluate(h6, occ, vir, d, pairs=3)
    assert full["stability"]["dimension"] == 0
    assert full["cycles"] == 1
    assert full["retained_fraction"] == pytest.approx(1.0)
    assert full["frozen_Ha"] == pytest.approx(full["relaxed_Ha"], abs=1e-12)
    for bad in (0, True, 4):
        with pytest.raises(ValueError, match="number"):
            ce_coherent.evaluate(h6, occ, vir, d, pairs=bad)
    with pytest.raises(ValueError, match="boundary"):
        ce_coherent.evaluate(h6, occ, vir, np.zeros_like(d))
    with pytest.raises(ValueError, match="frame"):
        ce_coherent.evaluate(h6, occ, vir[:, :2], d[:, :2])
    with pytest.raises(ValueError, match="density"):
        ce_coherent.evaluate(h6, occ, vir, d * 1j)
    with pytest.raises(ValueError, match="bath"):
        ce_coherent.evaluate(h6, occ, vir, d, bath=np.ones((1, 21)))


def test_positive_fock_gap_is_not_a_stability_test(h6):
    q = h6.mo_coeff[:, [2, 3]]
    f = np.diag(h6.mo_energy[[2, 3]])
    assert f[1, 1] > f[0, 0]
    x = h6.get_ovlp() @ q
    field = x @ np.array([[0.0, 2.0], [2.0, 0.0]]) @ x.T
    with pytest.raises(ArithmeticError, match="unstable"):
        ce_coherent._stability(h6, f, q, np.eye(2), 1, lib.pack_tril(field[None]))


@pytest.mark.parametrize("responsive", [False, True])
def test_joint_amplitude_and_spectator_stationarity(h6, responsive, monkeypatch):
    mf = copy(h6)
    field = np.zeros((1, 6, 6))
    if responsive:
        mf.ce_fixed_bath = True
        raw = np.random.default_rng(372).normal(size=(5, 6, 6))
        field = 0.016 * (raw + raw.swapaxes(1, 2))
    opt = dict(
        optimize_coefficients=True, bath=lib.pack_tril(field) if responsive else None
    )
    occ, vir = mf.mo_coeff[:, :3], mf.mo_coeff[:, 3:]
    u, v = _coordinates()
    d = u @ np.diag([0.8, -0.6, 0.2]) @ v.T
    ref, hessian = _determinants(mf, field, np.array([0.8, -0.6]), optimize=True)

    # Reconstruct the joint Hessian from the two factorizations. Singular
    # vector phases may reverse either local coordinate, but not the spectrum.
    factor = ce_coherent.ce_tdhf._factor
    blocks = []

    def collect(m):
        blocks.append(m.copy())
        return factor(m)

    monkeypatch.setattr(ce_coherent.ce_tdhf, "_factor", collect)
    compare = ce_coherent._coefficient_hessian
    coefficients = []

    def capture(*args):
        result = compare(*args)
        coefficients.append(result)
        return result

    monkeypatch.setattr(ce_coherent, "_coefficient_hessian", capture)
    row = ce_coherent.evaluate(mf, occ, vir, d, compare_clamped=True, **opt)
    if responsive:
        assert row["relaxed_Ha"] < row["clamped"]["relaxed_Ha"]
        assert row["clamped"]["coefficient_gradient_Ha"] < 1e-8
    assert row["coefficient_gap_Ha"] > 1e-8
    assert row["coefficient_gradient_Ha"] < 1e-8 and row["gradient_Ha"] < 1e-7
    assert row["stability"]["dimension"] == 2
    assert 0.5 < row["min_fidelity"] <= row["fidelity"] < 1
    assert row["initial_amplitudes"] == pytest.approx([0.8, 0.6])
    k, t = coefficients[0]
    np.testing.assert_allclose(
        blocks[1], k - t.T @ np.linalg.solve(blocks[0], t), atol=1e-12
    )
    matrix = 4 * np.block([[blocks[0], t], [t.T, k]])
    assert abs(hessian[0, 1]) > 1e-4
    np.testing.assert_allclose(np.abs(matrix), np.abs(hessian), rtol=0, atol=1e-6)
    for key, value in ref.items():
        limit = 1e-11 if key == "relaxed_Ha" else 5e-7
        np.testing.assert_allclose(row[key], value, atol=limit, rtol=0, err_msg=key)
    reverse = ce_coherent.evaluate(mf, occ, vir, -d, **opt)
    np.testing.assert_allclose(
        reverse["transition_dipole_au"],
        -np.asarray(row["transition_dipole_au"]),
        atol=1e-10,
    )


def test_lost_csf_identity_and_ambiguous_diagonal_space(h6):
    occ, vir = h6.mo_coeff[:, :3], h6.mo_coeff[:, 3:]
    u, v = _coordinates()
    with pytest.raises(ArithmeticError, match="initial CSF"):
        ce_coherent.evaluate(
            h6, occ, vir, u @ np.diag([0.8, 0.6, 0.2]) @ v.T, optimize_coefficients=True
        )
    with pytest.raises(ValueError, match="ambiguous"):
        ce_coherent.evaluate(
            h6, occ, vir, np.diag([1.0, 1.0, 0.2]), optimize_coefficients=True
        )


def test_no_spectator_limit_is_the_projected_singlet_matrix(h6):
    occ, vir = h6.mo_coeff[:, :3], h6.mo_coeff[:, 3:]
    u, v = _coordinates()
    d = u @ np.diag([0.8, -0.6, 0.2]) @ v.T
    result = ce_coherent.evaluate(h6, occ, vir, d, pairs=3, optimize_coefficients=True)
    h, p = occ @ u, vir @ v @ np.diag([1.0, -1.0, 1.0])
    mo = np.column_stack((h, p))
    eri = ao2mo.kernel(h6.with_df.get_eri(), mo, compact=False).reshape((6,) * 4)
    f = mo.T @ h6.get_fock() @ mo
    matrix = np.diag(np.diag(f)[3:] - np.diag(f)[:3])
    for i, j in np.ndindex(3, 3):
        matrix[i, j] += 2 * eri[i, i + 3, j, j + 3] - eri[i, j, i + 3, j + 3]
    e, c = np.linalg.eigh(matrix)
    assert result["stability"]["dimension"] == 2
    assert result["coefficient_gap_Ha"] == pytest.approx(e[1] - e[0], abs=1e-12)
    assert result["relaxed_Ha"] == pytest.approx(e[0], abs=1e-12)
    assert abs(result["amplitudes"] @ c[:, 0]) == pytest.approx(1.0, abs=1e-12)
