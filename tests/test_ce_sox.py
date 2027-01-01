"""Small-system spin, time-order and GW limits for the Ce SOX probe."""

from copy import copy
from itertools import product

import numpy as np
import pytest

from docs.branch_physics import ce_dynamic, ce_sox

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with lib.with_omp_threads(1):
        yield


def _reference(atoms, charge=0):
    mol = gto.M(atom=atoms, charge=charge, basis="sto-3g", verbose=0)
    mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13)
    n = len(mf.mo_energy)
    # Full four-index MO transformation, independent of the active DF path.
    eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False)
    return mf, eri.reshape((n,) * 4)


@pytest.fixture(scope="module")
def water():
    return _reference("O 0 0 0; H .3 .2 1.2; H .9 .1 .1")


def test_scalar_self_interaction_limit():
    mf, v = _reference("He 0 0 0; H 0 0 1", 1)
    gap = np.diff(mf.mo_energy)[0]
    expected = (v[1, 0, 1, 0] ** 2 / 2 - v[1, 1, 0, 1] ** 2) / gap
    direct, exchange, report = ce_sox.terms(mf, mf.mo_coeff[:, 1:])
    assert report["n_2h1p"] == report["n_2p1h"] == 1
    assert report["pole_margin_Ha"] == pytest.approx(gap)
    assert direct.item() == pytest.approx(2 * expected, abs=1e-13, rel=0)
    assert exchange.item() == pytest.approx(-expected, abs=1e-13, rel=0)


def _spin_orbitals(mf, eri):
    """Explicitly antisymmetrize both spin vertices before multiplying."""
    eps = mf.mo_energy
    co = np.flatnonzero(mf.mo_occ == 2)
    cv = np.flatnonzero(mf.mo_occ == 0)
    occ = list(product(co, (0, 1)))
    vir = list(product(cv, (0, 1)))
    n = len(cv)
    total = np.zeros((n, n))
    direct = np.zeros_like(total)
    # Active external spin up on both vertices. Keep both ordered pairs.
    for single, pair in ((occ, vir), (vir, occ)):
        for (i, si), (a, sa), (b, sb) in product(single, pair, pair):
            v = eri[cv, a, i, b] * (sa == 0 and si == sb)
            x = eri[cv, b, i, a] * (sb == 0 and si == sa)
            inv = 1 / (eps[cv] + eps[i] - eps[a] - eps[b])
            denom = (inv[:, None] + inv[None, :]) / 2
            total += 0.5 * np.outer(v - x, v - x) * denom
            direct += np.outer(v, v) * denom
    return direct, total


def test_explicit_spin_sum_nondiagonal_and_tile_invariance(water, monkeypatch):
    mf, eri = water
    direct, total = _spin_orbitals(mf, eri)
    assert abs((total - direct)[0, 1]) > 1e-5
    rot = np.array([[0.8, 0.6], [0.6, -0.8]])
    active = mf.mo_coeff[:, mf.mo_occ == 0] @ rot
    for step in [1, 1024]:
        monkeypatch.setattr(ce_sox, "_tile", lambda *args, step=step: step)
        d, x, _ = ce_sox.terms(mf, active)
        np.testing.assert_allclose(d, rot.T @ direct @ rot, atol=1e-12, rtol=0)
        np.testing.assert_allclose(d + x, rot.T @ total @ rot, atol=1e-12, rtol=0)


def test_direct_is_the_second_order_term_of_dynamic_gw(water):
    mf, _ = water
    active = mf.mo_coeff[:, mf.mo_occ == 0]
    direct, _, _ = ce_sox.terms(mf, active)

    # Freeze the HF orbitals. Scaling each whitened pair by sqrt(lambda)
    # scales the Coulomb interaction by lambda. Extrapolate G0W0/lambda².
    def scaled(lam):
        trial = copy(mf)
        trial.with_df = copy(mf.with_df)
        trial.with_df._cderi = np.vstack(list(mf.with_df.loop())) * np.sqrt(lam)
        answer, _ = ce_dynamic.onshell(trial, active)
        return answer / lam**2

    extrapolate = 2 * scaled(0.5e-5) - scaled(1e-5)
    np.testing.assert_allclose(extrapolate, direct, atol=1e-10, rtol=0)


def test_reordered_internal_mos_and_changed_zero(water):
    mf, _ = water
    active = mf.mo_coeff[:, mf.mo_occ == 0]
    a, b, _ = ce_sox.terms(mf, active)
    trial = copy(mf)
    perm = np.arange(len(mf.mo_energy))[::-1]
    trial.mo_energy = mf.mo_energy[perm] + 2.3
    trial.mo_occ = mf.mo_occ[perm]
    trial.mo_coeff = mf.mo_coeff[:, perm]
    c, d, _ = ce_sox.terms(trial, active)
    np.testing.assert_allclose([a, b], [c, d], atol=1e-12, rtol=0)


def test_poles_invariance_and_budget(water):
    mf = copy(water[0])
    active = mf.mo_coeff[:, mf.mo_occ == 0]
    with pytest.raises(ValueError, match="invariant"):
        ce_sox.terms(mf, active @ np.array([[0.8], [0.6]]))
    truncated = copy(mf)
    truncated.mo_occ = mf.mo_occ[:-1]
    truncated.mo_coeff = mf.mo_coeff[:, :-1]
    truncated.mo_energy = mf.mo_energy[:-1]
    with pytest.raises(ValueError, match="complete"):
        ce_sox.terms(truncated, active[:, :1])
    mf.mo_energy = mf.mo_energy.copy()
    mf.mo_energy[-1] = 2 * mf.mo_energy[-2] - mf.mo_energy[-3] + 1
    with pytest.raises(ValueError, match="pole"):
        ce_sox.terms(mf, active)
    assert ce_sox._budget(53, 256, 592, 309, 12) < 2 * 1024**3
    with pytest.raises(MemoryError, match="workspace"):
        ce_sox._budget(500, 900, 1200, 1400, 12)
