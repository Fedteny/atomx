"""Independent doubled TDHF + oscillator reference for the attachment vertex."""

from copy import copy

import numpy as np
import pytest

from docs.branch_physics import ce_dynamic, ce_gamma, ce_modes, ce_sox, ce_tdhf

pytest.importorskip("pyscf")
from pyscf import ao2mo, gto, lib, scf


@pytest.fixture(scope="module")
def water():
    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13)
        yield mf, mf.mo_coeff[:, mf.mo_occ == 0]


def _reference(mf, field, stiffness):
    """First-order equations in X, Y, displacement and momentum.

    Use explicit MO Coulomb integrals for every spin-summed vertex. The
    oscillator is a charge source and cannot exchange with the external line.
    """
    eps = mf.mo_energy
    n = len(eps)
    eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False).reshape(
        (n,) * 4
    )
    occupied = np.flatnonzero(mf.mo_occ)
    active = np.flatnonzero(mf.mo_occ == 0)
    i, a = np.repeat(occupied, len(active)), np.tile(active, len(occupied))
    j, b = i[:, None], a[:, None]
    direct = 2 * eri[j, b, i, a]
    aa = np.diag(eps[a] - eps[i]) + direct - eri[j, i, b, a]
    bb = direct - eri[j, a, b, i]
    f = mf.mo_coeff.T @ field @ mf.mo_coeff
    c = f[:, i, a]
    z = np.zeros_like(c)
    zero = np.zeros_like(stiffness)
    h = np.block(
        [
            [aa, bb, -c.T, z.T],
            [-bb, -aa, c.T, z.T],
            [z, z, zero, np.eye(len(c))],
            [-2 * c, -2 * c, stiffness, zero],
        ]
    )
    poles, modes = np.linalg.eig(h)
    assert np.isrealobj(poles) and sum(poles > 0) == len(i) + len(c)
    tc = np.zeros((len(active), len(active)))
    vertex = np.zeros_like(tc)
    for w, mode in zip(poles, modes.T, strict=True):
        if w < 0:
            continue
        x, y, u, v = np.split(mode, [len(i), 2 * len(i), 2 * len(i) + len(c)])
        scale = np.sqrt(x @ x - y @ y + u @ v)
        for k, en in enumerate(eps):
            j = eri[active, k][:, i, a]
            left = (2 * j @ (x + y) - f[:, active, k].T @ u) / (np.sqrt(2) * scale)
            hole = eri[active[:, None], i, k, a]
            particle = eri[active[:, None], a, k, i]
            if mf.mo_occ[k]:
                pole = en - w
                exchange = hole @ x + particle @ y
            else:
                pole = en + w
                exchange = particle @ x + hole @ y
            right = -exchange / (np.sqrt(2) * scale)
            inv = 1 / (eps[active] - pole)
            den = (inv[:, None] + inv[None, :]) / 2
            tc += den * np.outer(left, left)
            vertex += den * (np.outer(left, right) + np.outer(right, left)) / 2
    return tc, vertex, min(poles[poles > 0])


@pytest.mark.parametrize("outer", [False, True])
def test_doubled_vertex_and_static_limit(water, monkeypatch, outer):
    mf, active = water
    n = mf.mol.nao
    field = np.random.default_rng(841).normal(size=(2 if outer else 0, n, n))
    field = 0.008 * (field + field.swapaxes(1, 2))
    stiffness = np.array([[1.1, 0.13], [0.13, 1.4]]) if outer else np.zeros((0, 0))
    bath = None
    if outer:
        packed = lib.pack_tril(field)
        bath = np.linalg.solve(np.linalg.cholesky(stiffness), packed)

        # Substitute only the environment builder. Exercise the coupled
        # mode solve and all three self-energy contractions unchanged.
        def exterior(mf, bath, radius, split):
            return stiffness, packed, np.zeros(len(packed), int), 0.0

        monkeypatch.setattr(ce_modes, "exterior", exterior)
    direct, vertex, lowest = _reference(mf, field, stiffness)
    assert abs(vertex[0, 1]) > 1e-5
    rot = np.array([[0.8, 0.6], [-0.6, 0.8]])
    tc, extra, static, report = ce_gamma.terms(mf, active @ rot, bath=bath)
    coh, sex, _ = ce_tdhf.terms(mf, active, bath=bath)
    for value, expected in zip(
        (tc, extra, static), (direct, vertex, coh + sex), strict=True
    ):
        np.testing.assert_allclose(value, rot.T @ expected @ rot, atol=1e-12, rtol=0)
    assert report["lowest_Ha"] == pytest.approx(lowest, abs=1e-12, rel=0)
    assert report["mode_residual"] < 1e-11
    assert report["pole_margin_Ha"] > 0
    assert sum(report["irrep_sizes"]) == report["n_ph"] + len(field)


def test_bare_second_order_limit_and_exchange_off(water):
    mf, active = water
    direct, exchange, _ = ce_sox.terms(mf, active)

    # Scale Coulomb ERIs only, retaining the exact same HF lines and gaps.
    def scaled(lam):
        trial = copy(mf)
        trial.with_df = copy(mf.with_df)
        trial.with_df._cderi = np.vstack(list(mf.with_df.loop())) * np.sqrt(lam)
        return np.array(ce_gamma.terms(trial, active)[:2]) / lam**2

    weak = 2 * scaled(0.5e-5) - scaled(1e-5)
    np.testing.assert_allclose(weak, [direct, exchange], atol=1e-10, rtol=0)
    direct, exchange, _, _ = ce_gamma.terms(mf, active, exchange=False)
    expected, _ = ce_dynamic.onshell(mf, active)
    np.testing.assert_allclose(direct, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(exchange, np.zeros_like(exchange))


def test_reject_unstable_oscillator_and_unmatched_exterior(water):
    mf, active = water
    with pytest.raises(ArithmeticError, match="unstable"):
        ce_modes.solve(np.eye(1), np.eye(1), np.ones((1, 1)), np.eye(1))
    with pytest.raises(ValueError, match="stationary"):
        ce_gamma.terms(mf, active, radius=0.75)
    with pytest.raises(ValueError, match="stationary"):
        ce_gamma.terms(mf, active, bath=np.ones((1, 28)), radius=0.75)
    with pytest.raises(ValueError, match="incomplete"):
        ce_modes._basis(np.array([[0.4, 1.1, 2.4]]))
    with pytest.raises(ValueError, match="invariant"):
        ce_gamma.terms(mf, active @ np.array([[0.8], [0.6]]))

    # The stretched molecule has a positive gap but its active energy
    # interval extends through a pole of the interacting response.
    mol = gto.M(atom="O 0 0 0; H .3 .2 1.2; H .9 .1 .1", basis="sto-3g", verbose=0)
    trial = scf.RHF(mol).density_fit().run(conv_tol=1e-13)
    with pytest.raises(ArithmeticError, match="pole"):
        ce_gamma.terms(trial, trial.mo_coeff[:, trial.mo_occ == 0])


def test_d2_blocks_preserve_the_full_calculation():
    # Distort methane while preserving exactly the four D2 operations.
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    points = (signs * [0.55, 0.60, 0.70]) @ ce_modes._AXES
    atoms = [("C", (0.0, 0.0, 0.0))] + [("H", x) for x in points]
    with lib.with_omp_threads(1):
        mol = gto.M(atom=atoms, basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13)
        rot = np.linalg.qr(np.random.default_rng(537).normal(size=(4, 4)))[0]
        active = mf.mo_coeff[:, mf.mo_occ == 0] @ rot
        dense = ce_gamma.terms(mf, active)
        split = ce_gamma.terms(mf, active, split=True)
        assert split[-1]["irrep_sizes"] == [5] * 4
        assert split[-1]["canonical_residual"] < 1e-10
        assert split[-1]["max_offblock_norm"] < 1e-10
        np.testing.assert_allclose(split[:3], dense[:3], atol=1e-12, rtol=0)
        mixed = copy(mf)
        mixed.mo_coeff = np.column_stack((mf.mo_coeff[:, mf.mo_occ > 0], active))
        with pytest.raises(ValueError, match="D2"):
            ce_modes.canonical(mixed)
