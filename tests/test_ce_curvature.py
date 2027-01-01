"""Directional curvature independently checked against known spectra and H8."""

import numpy as np
import pytest

from docs.branch_physics import ce_curvature, ce_orbital


@pytest.mark.parametrize("bottom", [-0.1, 0.05])
def test_ritz_and_secant_detect_known_inertia(bottom):
    rng = np.random.default_rng(91)
    q = np.linalg.qr(rng.normal(size=(32, 32)))[0]
    h = q @ np.diag([bottom, *np.linspace(0.4, 1.1, 31)]) @ q.T

    def fun(x):
        return 0.5 * x @ h @ x, h @ x

    row = ce_curvature._audit(fun, np.zeros(len(h)), 24)
    assert not row["full_span"]
    assert row["smallest_ritz"] == pytest.approx(bottom, abs=1e-9, rel=0)
    assert row["ritz_residual_norm"] < 1e-7
    assert row["prefix_minimum"] >= row["smallest_ritz"] - 1e-12
    assert np.sign(row["energy_secants"][-1]["plus_Ha"]) == np.sign(bottom)


def test_rejects_inconsistent_gradient_and_early_breakdown():
    def broken(x):
        return x @ x, np.array([x[0], 2 * x[1], 3 * x[2], x[3] + x[1]])

    with pytest.raises(ArithmeticError, match="inconsistent"):
        ce_curvature._audit(broken, np.zeros(4), 3)
    with pytest.raises(ArithmeticError, match="unresolved"):
        ce_curvature._audit(lambda x: (x @ x, 2 * x), np.zeros(4), 3)


def test_h8_complete_ritz_matches_coordinate_hessian():
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(
            atom="H 0 0 0; H 0 .04 .69; H 2 0 0; H 2.1 .73 .03; H .3 2 .1; H .1 2 .79; H 2 2 0; H 2.8 2 .16",
            basis="sto-3g",
            verbose=0,
        )
        mf = scf.RHF(mol).density_fit(auxbasis="weigend")
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-10)
        occ, vir = mf.mo_coeff[:, :4], mf.mo_coeff[:, 4:]
        d = np.fliplr(np.eye(4)) @ np.diag([1.0, 0.15, 0.08, 0.01])
        model = ce_orbital._Chart(mf, occ, vir, d, None, 3)
        root, _ = ce_orbital._stationary(model)
        row = ce_curvature._audit(model.value, root, len(root))
        h = 1e-5
        columns = np.column_stack(
            [
                (model.value(root + v)[1] - model.value(root - v)[1]) / (2 * h)
                for v in h * np.eye(len(root))
            ]
        )
        eigen = np.linalg.eigvalsh(columns)
        assert row["full_span"] and row["dimension"] == 9
        assert 0 < eigen[0] < eigen[-1]
        np.testing.assert_allclose(
            [row["smallest_ritz"], row["largest_ritz"]],
            eigen[[0, -1]],
            atol=1e-7,
            rtol=0,
        )
