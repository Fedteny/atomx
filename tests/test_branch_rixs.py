"""Independent checks of signed vibrational and driven Kramers-Heisenberg paths."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import atomic_mass, electron_volt, hbar
from scipy.linalg import expm

from atomx.embedding import core_spectra, driven, vibronic


def _displacement(alpha, dim=44):
    """Fock-space operator in an enlarged basis, independent of Laguerre polynomials."""
    lowering = np.diag(np.sqrt(np.arange(1, dim)), 1)
    return expm(alpha * lowering.T - alpha.conjugate() * lowering)


def test_signed_displacements_closure_and_poisson():
    lc, lf = 0.81 + 0.34j, -0.41 + 0.17j
    a, b = vibronic.parallel_overlaps(lc, lf, 26, 7)
    dc, df = _displacement(lc), _displacement(lf)
    assert_allclose(a, dc.conj().T[:27, 0], atol=2e-14)
    assert_allclose(b, (df.conj().T @ dc)[:8, :27], atol=2e-14)
    assert_allclose(b @ a, df.conj().T[:8, 0], atol=3e-14)
    assert_allclose(abs(a) ** 2, vibronic.poisson_fc(abs(lc) ** 2, 26), atol=1e-15)
    assert_allclose(vibronic.displaced_overlap(1, 2, lf), df[1, 2], atol=1e-14)
    assert_allclose(vibronic.poisson_fc(0.0, 4), [1.0, 0.0, 0.0, 0.0, 0.0])
    assert_allclose(vibronic.fc_matrix(0, 5), np.eye(6))
    n = vibronic.nmax_for(90)
    assert_allclose(vibronic.poisson_fc(90, n).sum(), 1.0, atol=1e-13, rtol=0)


def test_duschinsky_nonorthogonal_metric_and_reverse():
    # The 00 and one-quantum matrix elements can be integrated by the
    # covariance of the product Gaussian. Cross terms catch the whitening
    # orientation and the 00 term detects missing coordinate Jacobians.
    J = np.array([[1.3, -0.2], [0.48, 0.73]])
    d = np.array([0.2, -0.4])
    f, i, T = vibronic.fc_duschinsky(J, d, [2, 3], [3, 1])
    A = np.eye(2) + J.T @ J
    x = -np.linalg.solve(A, J.T @ d)
    y = J @ x + d
    ground = (
        2
        * np.sqrt(abs(np.linalg.det(J)) / np.linalg.det(A))
        * np.exp(-0.5 * (x @ x + y @ y))
    )
    assert_allclose(T[0, 0], ground, atol=1e-14)
    rows = np.flatnonzero(f.sum(axis=1) == 1)[::-1]
    cols = np.flatnonzero(i.sum(axis=1) == 1)[::-1]
    assert_allclose(
        T[np.ix_(rows, cols)],
        2 * ground * (J @ np.linalg.inv(A) + np.outer(y, x)),
        atol=1e-14,
    )
    inv = np.linalg.inv(J)
    _, _, reverse = vibronic.fc_duschinsky(inv, -inv @ d, [3, 1], [2, 3])
    assert_allclose(reverse, T.T, atol=2e-14)


def test_multimode_and_duschinsky_match_explicit_tensor_product():
    lc = np.array([0.54, -0.8])
    lf = np.array([-0.22, 0.32])
    w = [0.1, 0.27]
    ix, amp = vibronic.kh_amplitudes_multimode(10.3, 10, lc, w, 0.05, lf, w, [3, 2])
    jx, rot = vibronic.kh_amplitudes_duschinsky(
        10.3,
        10,
        np.eye(2),
        -np.sqrt(2) * lc,
        w,
        0.05,
        np.eye(2),
        -np.sqrt(2) * lf,
        w,
        [3, 2],
        [3, 2],
    )
    assert_allclose(ix, jx)
    assert_allclose(amp, rot, atol=2e-14)
    a = np.kron(_displacement(-lc[0])[:4, 0], _displacement(-lc[1])[:3, 0])
    d = lc - lf
    b = np.kron(_displacement(d[0])[:4, :4], _displacement(d[1])[:3, :3])
    assert_allclose(amp, b @ (a / (0.3 - ix @ w + 0.05j)), atol=2e-13)


def test_morse_bound_states_satisfy_schrodinger_equation():
    mu = 7.001537
    re, we, xe = 1.09768, 0.29242, 0.00178
    r = np.linspace(0.6, 2.0, 4001)
    energies, p = vibronic.morse_bound_states(r, mu, re, we, xe, 4)
    dr = r[1] - r[0]
    assert_allclose(p @ p.T * dr, np.eye(5), atol=4e-13, rtol=0)
    kinetic = hbar**2 / (2 * mu * atomic_mass * 1e-20 * electron_volt)
    potential = we**2 / (4 * xe) * (1 - np.exp(-np.sqrt(xe / kinetic) * (r - re))) ** 2
    absolute = energies + we / 2 - xe / 4
    d2 = (
        -p[:, 4:] + 16 * p[:, 3:-1] - 30 * p[:, 2:-2] + 16 * p[:, 1:-3] - p[:, :-4]
    ) / (12 * dr**2)
    residual = -kinetic * d2 + (potential[2:-2] - absolute[:, None]) * p[:, 2:-2]
    assert np.max(np.linalg.norm(residual, axis=1) * np.sqrt(dr)) < 1e-8


def test_joint_floquet_vibration_against_full_resolvent():
    # Complex phases and a rectangular emission block. Direct
    # inversion in Fourier x electronic x vibrational product coordinates.
    grid = np.array([9.4, 9.78, 10.13])
    Eg = 0.35
    c = [("a", 10.0), ("b", 10.3)]
    f = [("u", 2.0), ("v", 2.26)]
    cc, ff = [("a", "b", 0.045 + 0.08j), ("b", "a", 0.07j)], [("v", "u", 0.02 - 0.03j)]
    dip = np.array([[1, 0.1j], [-0.8j, 0.36]])
    dcg = np.array([1, 0.4j])
    dfc = {(i[0], j[0]): dip[r, s] for r, i in enumerate(f) for s, j in enumerate(c)}
    wi, args = grid, (c, cc, f, ff, 0.31, (-1, 1), {"a": 1, "b": 0.4j}, dfc)
    w, amp = driven.dressed_vibronic_rixs(
        Eg, wi, 0.08, *args, lam_c=0.63, lam_f=-0.21, omega_vib=0.19, nmax_c=4, vmax_f=6
    )
    _, hc = driven.floquet_hamiltonian(c, 0.31, cc, (-1, 1))
    _, hf = driven.floquet_hamiltonian(f, 0.31, ff, (-1, 1))
    assert_allclose(hc[2, 1], 0.045 + 0.08j)
    assert_allclose(hc, hc.conj().T)
    ef, U = np.linalg.eigh(hf)
    H = np.kron(hc, np.eye(5)) + np.kron(np.eye(6), np.diag(0.19 * np.arange(5)))
    probe = np.kron(np.kron([0, 1, 0], dcg), _displacement(-0.63)[:5, 0])
    emit = np.kron(np.kron(np.eye(3), dip), _displacement(0.84)[:7, :5])
    for i, incident in enumerate(grid):
        response = np.linalg.solve((incident + Eg + 0.08j) * np.eye(30) - H, probe)
        assert_allclose(
            w[i], incident + Eg - ef[:, None] - 0.19 * np.arange(7), atol=1e-13
        )
        assert_allclose(
            amp[i], U.conj().T @ (emit @ response).reshape(6, 7), rtol=1e-12, atol=2e-13
        )
    # No nuclear displacement must reduce to the electronic KH response.
    _, zero = driven.dressed_vibronic_rixs(
        Eg, grid[0], 0.08, *args, lam_c=0, lam_f=0, omega_vib=0.19, nmax_c=3, vmax_f=4
    )
    _, electronic, *_ = driven.dressed_rixs_both(Eg, grid[0], 0.08, *args)
    assert_allclose(zero[0, :, 0], electronic, atol=1e-13)
    assert_allclose(zero[..., 1:], 0, atol=1e-15)


def test_interference_and_sum_over_floquet_states():
    # Two radiating bare states coupled via a common sideband. A symmetric
    # source has a dark antisymmetric mode. Incoherent sums miss that zero.
    args = (
        0.0,
        10.0,
        10.0,
        0.5,
        [("a", 2.0), ("b", 2.0), ("x", 2.31)],
        [("a", "x", 0.13), ("b", "x", 0.13)],
        0.31,
        (-1, 1),
        1.0,
    )
    w, wt, U, basis = driven.dressed_rixs_sticks(*args, {"a": 1.0, "b": 1.0})
    assert_allclose(wt.sum(), 8.0, atol=1e-13)
    assert_allclose(wt[np.isclose(w, 8.0)].sum(), 0, atol=1e-14)
    _, opposite, _, _ = driven.dressed_rixs_sticks(*args, {"a": 1.0, "b": -1.0})
    assert_allclose(opposite[np.isclose(w, 8.0)].sum(), 8.0, atol=1e-13)
    assert U.shape == (len(basis), len(basis))


def test_field_free_map_and_independent_final_cutoff():
    wi = np.array([10.0, 10.12])
    params = (10.0, 0.78, 0.16, 0.08, 1.0, -0.34, 0.16)
    sticks = vibronic.rixs_map(wi, *params, 3, 9)
    assert sticks.shape == (20, 3)
    w, a = driven.dressed_vibronic_rixs(
        0.0,
        wi,
        0.08,
        [("c", 10.0)],
        [],
        [("f", 1.0)],
        [],
        0.3,
        (-1, 1),
        1.0,
        {"f": 1.0},
        lam_c=0.78,
        lam_f=-0.34,
        omega_vib=0.16,
        nmax_c=3,
        vmax_f=9,
    )
    assert_allclose(sticks[:, 1], w[:, 1].ravel(), atol=1e-14)
    assert_allclose(sticks[:, 2], abs(a[:, 1].ravel()) ** 2, atol=1e-14)
    assert_allclose(a[:, [0, 2]], 0, atol=1e-15)
    axis = np.arange(6.0, 12.0, 0.02)
    image = vibronic.gaussian_broaden(sticks, axis, axis, 0.08, 0.1)
    assert_allclose(image.sum() * 0.02**2, sticks[:, 2].sum(), rtol=1e-12)


def test_cluster_zero_displacement_matches_existing_electronic_amplitude():
    # A full p6 determinant and two p5 d1 determinants at core bit offset 2.
    g = 63 << 2
    states = [g, (g ^ 4) | 1, (g ^ 4) | 2]
    E = np.array([0, 10.0, 10.12])
    V = np.eye(3, dtype=complex)
    V[1:, 1:] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    t = {(0, 2, 0): 1.0, (1, 2, 1): 1j}
    args = dict(ns=2, q_in=0, q_out=1, gamma=0.08)
    loss, el = core_spectra.rixs(E, V, states, t, 10.0, **args)
    vf, amp = vibronic.dress_rixs_1mode(
        E,
        V,
        states,
        t,
        10.0,
        lam_c=0,
        w_c=0.2,
        lam_f=0,
        w_f=0.2,
        nmax_c=3,
        vmax_f=6,
        **args,
    )
    assert np.linalg.norm(el) > 1.0
    assert_allclose(loss, vf)
    assert_allclose(amp[:, 0], el, atol=1e-13)
    assert_allclose(amp[:, 1:], 0, atol=1e-14)


@pytest.mark.parametrize(
    "call",
    [
        lambda: driven.floquet_hamiltonian([("a", 1.0), ("a", 2.0)], 0.1, [], (-1, 1)),
        lambda: driven.floquet_hamiltonian(
            [("a", 1.0)], 0.1, [("a", "bad", 0.3)], (-1, 1)
        ),
        lambda: driven.dressed_rixs_both(
            0, 10, 0.1, [("c", 1.0)], [], [("f", 1.0)], [], 0.3, (1, 2), 1.0, {"f": 1.0}
        ),
        lambda: vibronic.nmax_for(-1),
        lambda: vibronic.morse_bound_states([1.0], 7.0, 1.0, 0.2, 0.05, 2),
        lambda: vibronic.vibronic_kernel(0.0, 0.0, [0.0], [1.0], [[1.0]]),
        lambda: vibronic.fc_duschinsky([[0.0]], [0.0], 2),
        lambda: vibronic.fc_duschinsky([[1.0]], [0.0], 2, n_gh=1),
    ],
)
def test_invalid_inputs_are_not_silently_normalized(call):
    with pytest.raises(ValueError):
        call()


def test_weak_drive_sideband_weight_and_complex_phase():
    # |a,0> couples to |b,-1> with the convention H_ab=V. Its weak
    # satellite weight scales as |V|^2/detuning^2. The emission amplitude
    # before final-state mixing tests which off-diagonal is conjugated.
    detuning, carrier = 0.17, 0.4
    for v in (1.0e-4j, 2.0e-4 * np.exp(0.3j)):
        energies = [("a", 2.0), ("b", 2.0 + carrier + detuning)]
        w, wt, _, _ = driven.dressed_rixs_sticks(
            0.0,
            10.0,
            10.0,
            1.0,
            energies,
            [("a", "b", v)],
            carrier,
            (-1, 0),
            1.0,
            {"a": 1},
        )
        shift = np.hypot(detuning, 2 * abs(v))
        satellite = 8.0 - 0.5 * (detuning + shift)
        iw = np.argmin(abs(w - satellite))
        assert_allclose(w[iw], satellite, atol=1.0e-13)
        assert_allclose(wt[iw], abs(v / detuning) ** 2, rtol=5e-6, atol=1.0e-16)
        _, amp, _, _ = driven.dressed_rixs_both(
            0.0,
            2.0,
            0.1,
            energies,
            [("a", "b", v)],
            [("f", 0.1)],
            [],
            carrier,
            (-1, 0),
            {"a": 1},
            {("f", "b"): 1},
        )
        assert_allclose(
            amp[0],
            v.conjugate() / (0.1j * (-detuning + 0.1j) - abs(v) ** 2),
            rtol=1.0e-12,
            atol=1.0e-15,
        )


def test_offline_n2_experimental_replay():
    """Freeze the signed result, including a regression, without fetching the paper."""
    import runpy
    from pathlib import Path

    replay = Path(__file__).resolve().parents[1] / "docs/branch_physics/rixs_n2.py"
    report = runpy.run_path(str(replay))["score"]()
    assert report["samples_per_scan"] == 105 and len(report["peaks"]) == 21
    assert_allclose(report["mean_coherent_r"], 0.9071352572, rtol=2e-7)
    assert_allclose(report["mean_two_step_r"], 0.7711832691, rtol=2e-7)
    assert report["coherent_r"][1] < report["two_step_r"][1]
    assert report["peak_mae_meV"]["coherent_eV"] > report["peak_mae_meV"]["two_step_eV"]


def test_zero_core_displacement_does_not_clip_final_progression():
    # Absorption is exact with v_c=0. Emission into the displaced final
    # surface must retain an entire Poisson(9) progression independently.
    vf, isolated = vibronic.kh_amplitudes(
        10.0, 10.0, 0.0, 0.16, 0.2, 1.0, 3.0, 0.16, nmax_c=0
    )
    assert_allclose(np.sum(abs(isolated) ** 2) * 0.2**2, 1.0, rtol=1e-13)
    assert_allclose(
        abs(isolated) ** 2 * 0.2**2, vibronic.poisson_fc(9, len(vf) - 1), atol=3e-15
    )
    sticks = vibronic.rixs_map([10.0], 10.0, 0.0, 0.16, 0.2, 1.0, 3.0, 0.16, nmax_c=0)
    w, joint = driven.dressed_vibronic_rixs(
        0.0,
        10.0,
        0.2,
        [("c", 10.0)],
        [],
        [("f", 1.0)],
        [],
        0.3,
        (0, 0),
        1.0,
        {"f": 1.0},
        lam_c=0.0,
        lam_f=3.0,
        omega_vib=0.16,
        nmax_c=0,
        vmax_f=None,
    )
    assert_allclose(sticks[:, 1], w[0, 0], atol=1e-14)
    assert_allclose(sticks[:, 2], abs(joint[0, 0]) ** 2, atol=1e-14)
    assert_allclose(isolated, joint[0, 0], atol=1e-14)


@pytest.mark.parametrize("nf,nc", [(None, 25), (30, None)])
def test_mixed_surfaces_require_independent_cutoffs(nf, nc):
    with pytest.raises(ValueError, match="independent Duschinsky cutoffs"):
        vibronic.kh_amplitudes_duschinsky(
            15.0,
            10.0,
            [[1.0]],
            [-5 * np.sqrt(2)],
            [0.2],
            0.001,
            [[1.0]],
            [0.0],
            [0.2],
            nmax_f=nf,
            nmax_c=nc,
        )


@pytest.mark.parametrize("vf", [[np.nan], [np.inf], [1j]])
def test_joint_rejects_nonphysical_vibration(vf):
    with pytest.raises(ValueError, match="finite and real"):
        driven.dressed_rixs_with_overlaps(
            0.0,
            1.0,
            1.0,
            [("c", 1.0)],
            [],
            [("f", 2.0)],
            [],
            0.1,
            (0, 0),
            1.0,
            {"f": 1.0},
            vib_c=[0.0],
            vib_f=vf,
            absorption=[1.0],
            emission=[[1.0]],
        )


@pytest.mark.parametrize("ef", [1.0, 2.0])
def test_photon_spectra_exclude_closed_channels_but_retain_amplitudes(ef):
    params = (0.0, 1.0, 1.0, 1.0, [("f", ef)], [], 0.1, (0, 0), 1.0, {"f": 1.0})
    wo, weight, *_ = driven.dressed_rixs_sticks(*params)
    assert wo[0] <= 0
    assert weight[0] == 0
    _, amp, *_ = driven.dressed_rixs_coherent(*params)
    assert abs(amp[0]) == 1.0
    sticks = vibronic.rixs_map([1.0], 1.0, 0.0, 0.2, 1.0, ef, 0.0, 0.2, 0, 0)
    assert sticks[0, 1] <= 0 and sticks[0, 2] == 0.0
