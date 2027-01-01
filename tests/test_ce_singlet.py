"""Check constrained NTO pair relaxation in a four-electron determinant basis."""

from copy import copy

import numpy as np
import pytest
from scipy.optimize import minimize

from docs.branch_physics import ce_singlet

pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, gto, lib, scf


@pytest.fixture(scope="module")
def lih():
    with lib.with_omp_threads(1):
        mol = gto.M(atom="Li .15 0 -.12; H .8 -.5 1.39", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis="weigend")
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        yield mf


def _determinant_reference(mf, hole, particle, field):
    """Optimize a pure singlet by varying its full CI coefficients directly.

    Work in the unrotated six-orbital basis. The relaxed spectator may
    mix with every virtual combination orthogonal to the excited electron.
    """
    m = mf.mo_coeff
    n = m.shape[1]
    assert n == 6 and mf.mol.nelectron == 4
    eri = ao2mo.kernel(mf.with_df.get_eri(), m, compact=False).reshape((n,) * 4)
    h = m.T @ mf.get_hcore() @ m
    position = m.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ m
    response = m.T @ field @ m
    strings = fci.cistring.gen_occslst(range(n), 2)
    size = len(strings)
    addresses, block = fci.direct_spin1.pspace(h, eri, n, 4, np=size**2)
    assert len(addresses) == size**2

    def wedge(a, b):
        return np.array([a[i] * b[j] - a[j] * b[i] for i, j in strings])

    def expectation(ci):
        v = ci.ravel()[addresses]
        return v @ (block @ v)

    ground = np.zeros((size, size))
    ground[0, 0] = 1.0
    eg = expectation(ground)
    dg = fci.direct_spin1.make_rdm1(ground, n, 4)
    h0 = np.r_[hole, np.zeros(4)]
    p = np.r_[0.0, 0.0, particle]
    rest = np.r_[-hole[1], hole[0], np.zeros(4)]

    def csf(x):
        # Complete projective chart in the orthogonal complement of h,p.
        c = rest + np.r_[0.0, 0.0, x, -(particle[:-1] @ x) / particle[-1]]
        c /= np.linalg.norm(c)
        a, b = wedge(c, h0), wedge(c, p)
        return (np.outer(a, b) + np.outer(b, a)) / np.sqrt(2.0)

    def polarization(ci):
        change = fci.direct_spin1.make_rdm1(ci, n, 4) - dg
        z = np.einsum("aij,ji->a", response, change)
        return -0.5 * (z @ z)

    def objective(x):
        ci = csf(x)
        return expectation(ci) - eg + polarization(ci)

    initial = np.zeros(3)
    frozen = csf(initial)
    result = minimize(
        objective, initial, method="BFGS", jac="3-point", options=dict(gtol=2e-9)
    )
    assert np.linalg.norm(result.jac) < 1e-7
    relaxed = csf(result.x)
    for ci in (frozen, relaxed):
        assert np.linalg.norm(ci) == pytest.approx(1.0)
        assert abs(np.vdot(ci, ground)) < 1e-15
        assert fci.spin_op.spin_square0(ci, n, 4)[0] == pytest.approx(0, abs=1e-12)

    def moment(ci):
        tr = fci.direct_spin1.trans_rdm1(ground, ci, n, 4)
        return np.linalg.norm(np.einsum("aij,ji->a", position, tr))

    return dict(
        frozen_Ha=expectation(frozen) - eg,
        initial_Ha=objective(initial),
        initial_bath_Ha=polarization(frozen),
        relaxed_Ha=result.fun,
        relaxed_bath_Ha=polarization(relaxed),
        spectator_overlap=moment(relaxed) / moment(frozen),
        oscillator_strength=(2 / 3) * result.fun * moment(relaxed) ** 2,
    )


@pytest.mark.parametrize("use_bath", [False, True])
def test_four_electron_spin_pure_ci_and_relaxed_dipole(lih, use_bath):
    mf = copy(lih)
    rng = np.random.default_rng(849)
    field = np.zeros((1, 6, 6))
    if use_bath:
        x = rng.normal(size=(4, 6, 6))
        field = 0.012 * (x + x.swapaxes(1, 2))
        mf.ce_fixed_bath = True
    bath = lib.pack_tril(field) if use_bath else None
    occ, vir = mf.mo_coeff[:, :2], mf.mo_coeff[:, 2:]
    hole = np.array([0.28, 0.96])
    particle = np.array([2.0, 1.0, -1.0, 3.0]) / np.sqrt(15.0)
    other = np.array([0.0, 1.0, 1.0, 0.0]) / np.sqrt(2.0)
    density = np.outer(hole, particle) + 0.25 * np.outer([-hole[1], hole[0]], other)
    expected = _determinant_reference(mf, hole, particle, field)
    actual = ce_singlet.evaluate(mf, occ, vir, density, bath=bath)
    assert actual["leading_fraction"] == pytest.approx(16 / 17)
    assert actual["gradient_Ha"] < 1e-7 and actual["exclusion"] < 1e-9
    assert actual["spectator_overlap"] < 0.99999
    assert actual["relaxed_Ha"] < actual["initial_Ha"]
    for key, value in expected.items():
        tol = (
            2e-9
            if key in {"spectator_overlap", "relaxed_bath_Ha", "oscillator_strength"}
            else 1e-11
        )
        assert actual[key] == pytest.approx(value, abs=tol, rel=0)
    # An independent rotation of each space must preserve the selected
    # orbitals. Reversing and rescaling the mode must preserve the CSF.
    u, v = (np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (2, 4))
    rotated = ce_singlet.evaluate(
        mf, occ @ u, vir @ v, -3 * u.T @ density @ v, bath=bath
    )
    for key in expected:
        assert actual[key] == pytest.approx(rotated[key], abs=2e-10, rel=0)


def test_singlet_guards(lih):
    occ, vir = lih.mo_coeff[:, :2], lih.mo_coeff[:, 2:]
    with pytest.raises(ValueError, match="unresolved"):
        ce_singlet.evaluate(lih, occ, vir, np.eye(2, 4))
    with pytest.raises(ValueError, match="unresolved"):
        ce_singlet.evaluate(lih, occ, vir, np.zeros((2, 4)))
    density = np.eye(2, 4)
    density[1, 1] = 0
    with pytest.raises(ValueError, match="real"):
        ce_singlet.evaluate(lih, occ, vir, 1j * density)
    with pytest.raises(ValueError, match="bath"):
        ce_singlet.evaluate(lih, occ, vir, density, bath=np.empty((0, 1)))
    with pytest.raises(ValueError, match="frame"):
        ce_singlet.evaluate(lih, occ, vir[:, :3], density[:, :3])


def test_frame_and_frozen_exterior_control(lih):
    occ, vir = lih.mo_coeff[:, :2], lih.mo_coeff[:, 2:]
    d = np.outer([0.28, 0.96], [2.0, 1.0, -1.0, 3.0])
    with pytest.raises(ValueError, match="spectator"):
        ce_singlet.evaluate(lih, occ, vir[:, :1], d[:, :1])
    with pytest.raises(ValueError, match="real"):
        ce_singlet.evaluate(lih, occ, vir, np.full_like(d, np.nan))
    ref = copy(lih)
    ref.converged = False
    with pytest.raises(ValueError, match="converged"):
        ce_singlet.evaluate(ref, occ, vir, d)
    clamped = ce_singlet.evaluate(lih, occ, vir, d)
    ref = copy(lih)
    ref.ce_fixed_bath = True
    with pytest.raises(ValueError, match="packed"):
        ce_singlet.evaluate(ref, occ, vir, d, bath=np.zeros((1, 20)))
    response = ce_singlet.evaluate(
        ref, occ, vir, d, bath=np.full((1, 21), 0.02), compare_clamped=True
    )
    assert response["clamped"] == pytest.approx(clamped)
    assert response["relaxed_Ha"] < clamped["relaxed_Ha"]
