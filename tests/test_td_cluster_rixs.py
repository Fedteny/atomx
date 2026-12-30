"""Anchors for embedding.td_cluster_rixs (SFC2: finite-pulse trRIXS).

T1  pump off: the time-domain amplitude equals the static identity
    A_f = e^{-i E_f T} i KH_f(w') e~(w' - w_in), w' = w_out + E_f - E_g,
    complex, every final state, after Richardson extrapolation in dt.
T2  midpoint propagator is second order: error ratio ~4 on halving dt.
T3  a constant Peierls phase is a gauge transformation (c_2 -> e^{i phi} c_2;
    the on-site probe dipoles are invariant): sum_f |A_f|^2 is unchanged.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from atomx.embedding import floquet_cluster as fc
from atomx.embedding import td_cluster_rixs as td

M = fc.HubbardDimerL3(t=0.4, U=4.0, Uc=3.0)
H0g, Kg, H0I, KI = M.time_parts()
GAMMA = 0.6
TAU, SIG, T_END = 60.0, 8.0, 220.0


def _setup(phi):
    Hg = lambda t: td.peierls_hamiltonian(H0g, Kg, M.t, phi(t))  # noqa: E731
    HI = lambda t: td.peierls_hamiltonian(H0I, KI, M.t, phi(t))  # noqa: E731
    Din = M.dipole(np.array([1.0, 0, 0]), (1.0, -1.0))
    Dout = M.dipole(np.array([0, 0.6, 0.8]))
    Eg, Vg = np.linalg.eigh(td.peierls_hamiltonian(H0g, Kg, M.t, phi(0.0)))
    return Hg, HI, Din, Dout, Eg, Vg


def _run(dt, phi, w_in, w_out):
    Hg, HI, Din, Dout, Eg, Vg = _setup(phi)
    tg = np.arange(0.0, T_END + 0.5 * dt, dt)
    return td.trrixs_amplitudes(Hg, HI, Din, Dout, Vg[:, 0], Vg, tg,
                                td.gaussian_probe(TAU, SIG), w_in, GAMMA, w_out)


def _analytic(w_in, w_out):
    Hg, HI, Din, Dout, Eg, Vg = _setup(lambda t: 0.0)
    EI, VI = np.linalg.eigh(HI(0.0))
    ft = td.gaussian_probe_ft(TAU, SIG)
    A = np.zeros((len(Eg), len(w_out)), complex)
    for f in range(len(Eg)):
        for j, wo in enumerate(w_out):
            wp = wo + Eg[f] - Eg[0]
            G = VI @ np.diag(1.0 / (wp + Eg[0] - EI + 0.5j * GAMMA)) @ VI.conj().T
            kh = (Dout @ Vg[:, f]).conj() @ G @ (Din @ Vg[:, 0])
            A[f, j] = np.exp(-1j * Eg[f] * T_END) * 1j * kh * ft(wp - w_in)
    return A


def _l3(Din):
    _, HI, _, _, Eg, Vg = _setup(lambda t: 0.0)
    EI, VI = np.linalg.eigh(HI(0.0))
    w = np.abs(VI.conj().T @ (Din @ Vg[:, 0])) ** 2
    lo = np.median(EI) > EI
    return EI[lo][np.argmax(w[lo])] - Eg[0]


@pytest.fixture(scope="module")
def static_runs():
    Din = _setup(lambda t: 0.0)[2]
    w_in = _l3(Din)
    w_out = w_in - np.array([-0.05, 0.0, 0.154, 0.2, 0.5])
    runs = {dt: _run(dt, lambda t: 0.0, w_in, w_out) for dt in (0.04, 0.02)}
    return runs, _analytic(w_in, w_out)


def test_T1_static_identity(static_runs):
    runs, ref = static_runs
    rich = (4 * runs[0.02] - runs[0.04]) / 3
    assert np.abs(rich - ref).max() < 2e-5 * np.abs(ref).max()


def test_T2_second_order(static_runs):
    runs, ref = static_runs
    e1 = np.abs(runs[0.04] - ref).max()
    e2 = np.abs(runs[0.02] - ref).max()
    assert 3.3 < e1 / e2 < 4.7


def test_T3_constant_phase_is_spectrally_invisible():
    Din = _setup(lambda t: 0.0)[2]
    w_in = _l3(Din)
    w_out = w_in - np.array([0.0, 0.154])
    a = _run(0.04, lambda t: 0.0, w_in, w_out)
    b = _run(0.04, lambda t: 0.9, w_in, w_out)
    assert np.allclose((np.abs(a) ** 2).sum(0), (np.abs(b) ** 2).sum(0), rtol=1e-8)


def _single_reference(Hg, HI, Din, Dout, initial, final, times, probe, w_in, gamma, w_out):
    """Original single-channel formula with the full time and Fourier matrices."""
    dt = times[1] - times[0]
    psi = initial
    chi = np.zeros((len(times), len(Din)), complex)
    for k, t in enumerate(times[:-1]):
        mid = t + 0.5 * dt
        nxt = expm(-1j * dt * Hg(mid)) @ psi
        half = expm(-0.5j * dt * (HI(mid) - 0.5j * gamma * np.eye(len(Din))))
        source = Din @ ((psi + nxt) / 2) * probe(mid) * np.exp(-1j * w_in * mid)
        chi[k + 1] = half @ (half @ chi[k] + dt * source)
        psi = nxt
    bras = np.empty((len(times), *final.T.shape), complex)
    bras[-1] = final.conj().T
    for k in range(len(times) - 1, 0, -1):
        bras[k - 1] = bras[k] @ expm(-1j * dt * Hg(times[k] - 0.5 * dt))
    emit = np.einsum("tfi,ij,tj->tf", bras, Dout.conj().T, chi)
    weights = np.full(len(times), dt)
    weights[[0, -1]] *= 0.5
    return ((np.exp(1j * np.outer(w_out, times)) * weights) @ emit).T


def test_shared_time_evolution_and_blocked_frequencies(monkeypatch):
    Hg, HI, Din, Dout, _, Vg = _setup(lambda t: 0.7 * np.sin(1.5 * t + 0.4))
    second = M.dipole(np.array([0.4, 0.3, -0.7]))
    dipoles = [Dout + 0.3j * second, second - 1j * Dout, -Dout]
    times = np.linspace(0.0, 3.0, 51)
    # Non-contiguous, out of order, including a repeated frequency.
    w_out = np.array([0.5, 0, -1.0, 0, 0.2, 0, -1.0, 0, 0.4])[::-2]
    args = Vg[:, 0], Vg[:, ::2], times, td.gaussian_probe(1.3, 0.5), 0.8, GAMMA, w_out
    ref = np.stack([_single_reference(Hg, HI, Din, d, *args) for d in dipoles])
    assert np.max(np.abs(ref)) > 1e-6
    calls = []
    original = td._step

    def count(H, dt):
        calls.append(H.shape)
        return original(H, dt)

    monkeypatch.setattr(td, "_step", count)
    for block in (1, 3, 32):
        calls.clear()
        actual = td.trrixs_amplitudes_batch(Hg, HI, Din, dipoles, *args, block_size=block)
        assert len(calls) == 3 * (len(times) - 1)
        assert actual.shape == ref.shape
        assert np.max(np.abs(actual - ref)) <= 1e-11 * max(1, np.max(np.abs(ref)))
        spectrum = (np.abs(actual) ** 2).sum(0)
        expected = (np.abs(ref) ** 2).sum(0)
        assert np.max(np.abs(spectrum - expected)) <= 3e-11 * max(1, expected.max())
    single = td.trrixs_amplitudes(Hg, HI, Din, dipoles[0], *args)
    np.testing.assert_allclose(single, ref[0], atol=1e-11, rtol=0)
    scalar = td.trrixs_amplitudes(Hg, HI, Din, dipoles[0], *args[:-1], w_out[1])
    np.testing.assert_allclose(scalar, ref[0, :, 1:2], atol=1e-11, rtol=0)


def test_batch_rejects_invalid_dipoles_and_block_size_before_propagation():
    _, _, Din, Dout, _, Vg = _setup(lambda t: 0)
    args = Vg[:, 0], Vg, np.arange(3), td.gaussian_probe(1, 1), 0.8, GAMMA, [0.2]
    for bad in ([], Dout, [Dout.T], [Dout * np.nan]):
        with pytest.raises(ValueError, match="D_outs"):
            td.trrixs_amplitudes_batch(None, None, Din, bad, *args)
    for block in (0, -1, 1.1, True):
        with pytest.raises(ValueError, match="block_size"):
            td.trrixs_amplitudes_batch(None, None, Din, [Dout], *args, block_size=block)
