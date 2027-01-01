"""Independent singlet TDHF response, indirect bath and mode tests."""

import numpy as np
import pytest

from docs.branch_physics import ce_response, ce_tdhf

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf, tdscf


@pytest.fixture(scope="module")
def water():
    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="6-31g*", verbose=0)
        mf = scf.RHF(mol).density_fit(auxbasis="weigend").run(conv_tol=1e-12)
        yield mf


def _reference(mf, active, field):
    """Apply PySCF to unit vectors, then use four-index ERIs for W-v."""
    n = len(mf.mo_occ)
    occ = np.flatnonzero(mf.mo_occ)
    vir = np.flatnonzero(mf.mo_occ == 0)
    i, a = np.repeat(occ, len(vir)), np.tile(vir, len(occ))
    ph = len(i)
    vind, _ = tdscf.rhf.gen_tdhf_operation(mf)
    rpa = vind(np.eye(2 * ph)).T
    f = mf.mo_coeff.T @ field @ mf.mo_coeff
    outer = -np.einsum("pab,pcd->abcd", f, f)
    # Only the Hartree field of classical charges participates.
    b = 2 * outer[i, a][:, i, a]
    rpa += np.block([[b, b], [-b, -b]])
    aa, bb = rpa[:ph, :ph], rpa[:ph, ph:]
    bare = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False).reshape(
        (n,) * 4
    )
    source = (bare + outer)[i, a].reshape(ph, -1)
    response = np.linalg.solve(rpa, np.vstack([source, -source]))
    wc = outer - 2 * (source.T @ (response[:ph] + response[ph:])).reshape((n,) * 4)
    q = mf.mo_coeff.T @ mf.get_ovlp() @ active
    coh = 0.5 * q.T @ np.einsum("ijjk->ik", wc) @ q
    sex = -q.T @ np.einsum("ijjk,j->ik", wc, mf.mo_occ / 2) @ q
    return aa + bb, aa - bb, coh, sex, rpa


@pytest.mark.parametrize("bath_on", [False, True])
def test_pyscf_ao_response_and_projections(water, bath_on):
    rng = np.random.default_rng(5521)
    mf = water
    n = mf.mol.nao
    virtual = mf.mo_coeff[:, mf.mo_occ == 0]
    q = np.linalg.qr(rng.normal(size=(virtual.shape[1], 3)))[0]
    active = virtual @ q
    field = rng.normal(size=(4, n, n)) if bath_on else np.zeros((1, n, n))
    field = 0.004 * (field + field.swapaxes(1, 2))
    bath = lib.pack_tril(field) if bath_on else None
    expected = _reference(mf, active, field)
    plus, minus = ce_tdhf.blocks(mf, active, bath=bath)
    coh, sex, report = ce_tdhf.terms(mf, active, bath=bath, onset=True)
    for mat, target in zip((plus, minus, coh, sex), expected[:4], strict=True):
        np.testing.assert_allclose(mat, target, atol=2e-13, rtol=0)
    assert report["scaled_residual"] < 1e-12
    assert np.linalg.norm(np.tril(coh + sex, -1)) > 1e-6
    # Independent doubled non-Hermitian problem. PySCF's tiled spin
    # normalization is X^T X - Y^T Y = 1/2 for restricted orbitals.
    e, u = np.linalg.eig(expected[-1])
    assert np.max(abs(e.imag)) < 1e-10
    k = np.flatnonzero(e.real > 0)
    j = k[np.argmin(e.real[k])]
    x, y = np.split(u[:, j].real, 2)
    scale = np.sqrt(0.5 / (x @ x - y @ y))
    xy = [tuple((scale * t).reshape(sum(mf.mo_occ > 0), -1) for t in (x, y))]
    strength = mf.TDHF().oscillator_strength(e=e[[j]].real, xy=xy)[0]
    onset = report["onset"]
    assert onset["energy_Ha"] == pytest.approx(e[j].real, abs=1e-11, rel=0)
    assert onset["oscillator_strength"] == pytest.approx(strength, abs=1e-11, rel=0)
    assert 0 < onset["oxygen_to_active"] < 1
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    a, b, r = ce_tdhf.terms(mf, active @ rotation, bath=bath, onset=True)
    np.testing.assert_allclose(a, rotation.T @ coh @ rotation, atol=1e-13, rtol=0)
    np.testing.assert_allclose(b, rotation.T @ sex @ rotation, atol=1e-13, rtol=0)
    assert onset["oxygen_to_active"] == pytest.approx(
        r["onset"]["oxygen_to_active"], abs=1e-11, rel=0
    )


def test_no_exchange_limit_matches_auxiliary_rpa(water):
    active = water.mo_coeff[:, 5:10]
    n = water.mol.nao
    bath = 0.005 * np.random.default_rng(123).normal(size=(5, n * (n + 1) // 2))
    for field in (None, bath):
        occ, vir, gaps, ph, source, _ = ce_tdhf._pairs(water, active, field)
        df = water.with_df
        plus, minus = ce_tdhf._blocks(
            df, occ, vir, gaps, ph, include_minus=True, exchange=False
        )
        np.testing.assert_array_equal(minus, np.diag(gaps.ravel()))
        c, s, _ = ce_tdhf._solve(
            plus, ce_tdhf._factor(plus), ph, source, df.get_naoaux(), len(gaps)
        )
        _, expected_c, expected_s, _ = ce_response.terms(water, active, bath=field)
        np.testing.assert_allclose(c, expected_c, atol=1e-13, rtol=0)
        np.testing.assert_allclose(s, expected_s, atol=1e-13, rtol=0)


def test_reject_instability_and_unresolved_mode(water):
    n = water.mol.nao
    bath = np.random.default_rng(8).normal(size=(3, n * (n + 1) // 2))
    with pytest.raises(ArithmeticError, match="unstable"):
        ce_tdhf.terms(water, water.mo_coeff[:, 5:8], bath=bath)
    with pytest.raises(ValueError, match="isolated"):
        ce_tdhf._lowest(np.eye(2), np.eye(2), np.eye(2))
    with pytest.raises(MemoryError, match="workspace"):
        ce_tdhf._budget(13568, 1072, 309, 12)
