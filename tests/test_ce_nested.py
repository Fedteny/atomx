"""Validate the nested spectator constraint against eight-electron determinants."""

from copy import copy

import numpy as np
import pytest
from scipy.optimize import minimize

from docs.branch_physics import ce_coherent, ce_nested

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


def _projected_ci(mf, fields):
    """Project the full CI operator onto signed spectator determinant products.

    In the NTO basis there is just one occupied/empty spectator pair.
    Expand its two spin orbitals separately as cos(theta)|3> + sin(theta)|7>.
    Group the determinants by the number of spectator replacements, including
    both paths for the mixed product. No orbital Fock matrix is used here.
    """
    mo = mf.mo_coeff[:, [3, 2, 1, 0, 4, 5, 6, 7]]
    eri = ao2mo.kernel(mf.with_df.get_eri(), mo, compact=False).reshape((8,) * 4)
    h = mo.T @ mf.get_hcore() @ mo
    op = fci.direct_spin1
    ham = op.absorb_h1e(h, eri, 8, 8, 0.5)
    g = np.zeros((70, 70))
    g[0, 0] = 1.0
    eg = op.energy(h, eri, g, 8, 8)

    def string(i, swap):
        occupied = list(range(4))
        if i is not None:
            occupied[i] += 4
        if swap:
            occupied[3] = 7
        inversions = sum(
            x > y for j, x in enumerate(occupied) for y in occupied[j + 1 :]
        )
        addr = fci.cistring.str2addr(8, 4, sum(1 << x for x in occupied))
        return addr, (-1) ** inversions

    basis = np.zeros((3, 3, 70, 70))
    for i in range(3):
        for alpha in (0, 1):
            for beta in (0, 1):
                a, sa = string(i, alpha)
                b, sb = string(None, beta)
                basis[i, alpha + beta, a, b] += sa * sb / np.sqrt(2)
                basis[i, alpha + beta, b, a] += sa * sb / np.sqrt(2)
    basis = basis.reshape(-1, 70, 70)
    flat = basis.reshape(len(basis), -1)
    energy = flat @ np.stack([op.contract_2e(ham, x, 8, 8).ravel() for x in basis]).T
    field = []
    for matrix in mo.T @ fields @ mo:
        values = np.stack([op.contract_1e(matrix, x, 8, 8).ravel() for x in basis])
        field.append(
            flat @ values.T
            - np.vdot(g, op.contract_1e(matrix, g, 8, 8)) * (flat @ flat.T)
        )
    field = np.asarray(field)
    mu = mo.T @ mf.mol.intor_symmetric("int1e_r", comp=3) @ mo
    dipole = np.stack(
        [np.einsum("aij,ji->a", mu, op.trans_rdm1(g, x, 8, 8)) for x in basis]
    )

    def solve(k):
        def vector(x):
            c, s = np.cos(x[0]), np.sin(x[0])
            a = np.zeros(3)
            a[0] = 1
            a[1:k] = x[1:]
            return np.kron(a / np.linalg.norm(a), [c * c, c * s, s * s])

        def objective(x):
            v = vector(x)
            z = v @ field @ v
            return v @ energy @ v - eg - 0.5 * (z @ z)

        result = minimize(
            objective, np.zeros(k), method="BFGS", jac="3-point", options={"gtol": 2e-9}
        )
        assert np.linalg.norm(result.jac) < 1e-7
        v = vector(result.x)
        assert np.linalg.norm(v @ flat) == pytest.approx(1.0)
        z = v @ field @ v
        return result.fun, v @ dipole, -0.5 * (z @ z)

    return solve


@pytest.mark.parametrize("responsive", [False, True])
def test_nested_variation_and_cost_of_freezing_orbitals(h8, responsive):
    mf = copy(h8)
    field = np.zeros((1, 8, 8))
    if responsive:
        mf.ce_fixed_bath = True
        raw = np.random.default_rng(987).normal(size=(4, 8, 8))
        field = 0.004 * (raw + raw.swapaxes(1, 2))
    bath = lib.pack_tril(field) if responsive else None
    reference = _projected_ci(mf, field)
    occ, vir = mf.mo_coeff[:, :4], mf.mo_coeff[:, 4:]
    d = np.fliplr(np.eye(4)) @ np.diag([1.0, 0.15, 0.08, 0.01])
    nested = []
    original = []
    for k in (1, 2, 3):
        row = ce_nested.evaluate(mf, occ, vir, d, bath=bath, pairs=k)
        free = ce_coherent.evaluate(
            mf, occ, vir, d, bath=bath, pairs=k, optimize_coefficients=k > 1
        )
        energy, dipole, polar = reference(k)
        assert row["frame_pairs"] == 3
        assert row["spectator_occupied"] == row["spectator_virtual"] == 1
        assert row["stability"]["dimension"] == k
        assert row["frame_exclusion"] < 1e-9
        assert row["coefficient_gradient_Ha"] < 1e-8 and row["gradient_Ha"] < 1e-7
        assert row["relaxed_Ha"] == pytest.approx(energy, abs=1e-11, rel=0)
        assert row["relaxed_bath_Ha"] == pytest.approx(polar, abs=1e-9, rel=0)
        np.testing.assert_allclose(
            row["transition_dipole_au"], dipole, atol=2e-7, rtol=0
        )
        assert row["initial_Ha"] == pytest.approx(free["initial_Ha"], abs=1e-12)
        if k == 3:
            assert {key: row[key] for key in free if key != "stability"} == {
                key: val for key, val in free.items() if key != "stability"
            }
            assert row["stability"]["dimension"] == free["stability"]["dimension"]
        nested.append(row["relaxed_Ha"])
        original.append(free["relaxed_Ha"])
    assert nested[0] > nested[1] > nested[2]
    assert nested[0] > original[0] and nested[1] > original[1]
    # A growing fixed orbital set can reverse the apparent rank trend.
    assert original[1] < original[2]


def test_invalid_rank_and_inconsistent_frozen_frame(h8):
    occ, vir = h8.mo_coeff[:, :4], h8.mo_coeff[:, 4:]
    for rank in (True, 0, 4):
        with pytest.raises(ValueError, match="one, two or three"):
            ce_nested.evaluate(h8, occ, vir, np.eye(4), bath=None, pairs=rank)
    for x in ([1.0, 0.3, 0.3, 0.1], [1.0, 0.4, 0.1, 0.1], [1.0, 0.4, 0.0, 0.0]):
        with pytest.raises(ValueError, match="ambiguous|boundary"):
            ce_nested.evaluate(h8, occ, vir, np.diag(x), bath=None, pairs=1)
