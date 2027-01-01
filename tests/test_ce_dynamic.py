"""Independent on-shell and pole checks for the Ce:YAG dynamic control."""

from copy import copy

import numpy as np
import pytest

from docs.branch_physics import ce_dynamic as dyn

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf


def _reference(atoms, charge=0):
    with lib.with_omp_threads(1):
        mol = gto.M(atom=atoms, charge=charge, basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13)
        n = len(mf.mo_energy)
        eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False)
        return mf, eri.reshape((n,) * 4)


def test_single_mode_closed_form():
    mf, v = _reference("He 0 0 0; H 0 0 1", charge=1)
    k = v[0, 1, 0, 1]
    source = v[1, 1, 0, 1]
    gap = mf.mo_energy[1] - mf.mo_energy[0]
    omega = np.sqrt(gap * (gap + 4 * k))
    expected = (2 * gap / omega) * (k**2 / (gap + omega) - source**2 / omega)
    with lib.with_omp_threads(1):
        result, report = dyn.onshell(mf, mf.mo_coeff[:, 1:])
    assert report["n_ph"] == 1
    assert report["min_frequency_Ha"] == pytest.approx(omega, abs=1e-13)
    assert result.item() == pytest.approx(expected, abs=1e-13)


@pytest.fixture(scope="module")
def water():
    # Deliberately asymmetric molecule gives a nonzero off-diagonal self-energy.
    return _reference("O 0 0 0; H .3 .2 1.2; H .9 .1 .1")


def _doubled_reference(mf, eri):
    """Explicit positive-frequency X,Y eigenvectors and four-index integrals."""
    eps = mf.mo_energy
    occ = np.flatnonzero(mf.mo_occ == 2)
    active = np.flatnonzero(mf.mo_occ == 0)
    i, a = np.repeat(occ, len(active)), np.tile(active, len(occ))
    b = 2 * eri[i, a][:, i, a]
    h = np.diag(eps[a] - eps[i]) + b
    poles, modes = np.linalg.eig(np.block([[h, b], [-b, -h]]))
    assert np.isrealobj(poles) and np.count_nonzero(poles > 0) == len(i)
    sigma = np.zeros((len(active), len(active)))
    for w, q in zip(poles, modes.T, strict=True):
        if w < 0:
            continue
        x, y = np.split(q, 2)
        charge = (x + y) * np.sqrt(2 / (x @ x - y @ y))
        for n, en in enumerate(eps):
            pole = en - w if mf.mo_occ[n] else en + w
            vertex = eri[active, n][:, i, a] @ charge
            sigma += np.outer(vertex / (eps[active] - pole), vertex)
    return (sigma + sigma.T) * 0.5


def test_doubled_rpa_and_active_covariance(water):
    mf, eri = water
    expected = _doubled_reference(mf, eri)
    assert abs(expected[0, 1]) > 1e-4
    rot = np.array([[0.8, 0.6], [0.6, -0.8]])
    active = mf.mo_coeff[:, mf.mo_occ == 0] @ rot
    with lib.with_omp_threads(1):
        result, info = dyn.onshell(mf, active)
    np.testing.assert_allclose(result, rot.T @ expected @ rot, atol=1e-12, rtol=0)
    assert info["max_relative_mode_residual"] < 1e-11
    assert info["static_error_Ha"] < 1e-12
    assert info["pole_margin_Ha"] > 0


def test_reject_noninvariant_and_pole_crossing(water):
    mf = copy(water[0])
    active = mf.mo_coeff[:, mf.mo_occ == 0]
    with pytest.raises(ValueError, match="invariant"):
        dyn.onshell(mf, active @ np.array([[0.6], [0.8]]))
    mf.mo_energy = mf.mo_energy.copy()
    mf.mo_energy[-1] += 20
    with lib.with_omp_threads(1), pytest.raises(ValueError, match="pole"):
        dyn.onshell(mf, active)


def test_preflight_limits():
    assert dyn._budget(4240, 592, 133, 12) < 2 * 1024**3
    with pytest.raises(MemoryError, match="budget"):
        dyn._budget(6360, 592, 173, 12)
    with pytest.raises(MemoryError, match="budget"):
        dyn._budget(4240, 10000, 133, 12)
