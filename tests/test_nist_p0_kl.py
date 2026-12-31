"""Independent magnetic, radial and dispersive checks on closed-shell removal."""

import json
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import two_body_angular
from atomx.methods import hole_self_energy as se
from atomx.methods import mbpt
from atomx.methods.mbpt_transitions import mbpt2_orbital_energy_shift
from docs.nist_p0 import kl


@pytest.mark.parametrize(
    "h,a,same",
    [
        (-1, -1, True),
        (-2, -2, True),
        (1, 1, False),
        (-2, 2, False),
        (-2, -3, False),
        (-1, -2, False),
    ],
)
def test_signed_magnetic_sum_and_average_configuration_trace(h, a, same):
    rng = np.random.default_rng(8)
    direct = {
        i: rng.normal(size=3)
        for i in set(mbpt._allowed_k_range(h, h)) & set(mbpt._allowed_k_range(a, a))
    }
    exchange = (
        direct if same else {i: rng.normal(size=3) for i in mbpt._allowed_k_range(h, a)}
    )
    gh, ga = 2 * abs(h), 2 * abs(a)
    m = range(1 - gh, gh, 2)
    n = range(1 - ga, ga, 2)
    norm = np.zeros(3)
    trace = np.zeros(3)
    for i, j, k, l in product(m, n, m, n):
        d = sum(c * direct[t] for t, c in two_body_angular(h, i, a, j, h, k, a, l))
        x = sum(c * exchange[t] for t, c in two_body_angular(h, i, a, j, a, l, h, k))
        norm += (d - x) ** 2
        if (i, j) == (k, l):
            trace += d - x
    w = se._weights(h, a, h, a, direct, exchange, same)
    scalar = se._scalar(h, a, direct, exchange, same)
    np.testing.assert_allclose(w, norm / (gh * (1 + same)), rtol=0, atol=5e-13)
    np.testing.assert_allclose(
        scalar, trace**2 / (gh**2 * (ga - int(same))), rtol=0, atol=5e-13
    )
    assert np.all(w >= scalar - 1e-13)


@pytest.mark.parametrize("offset", [0.0, 1e-11, -1e-11, 0.29, -0.39])
def test_retarded_pv_and_density_across_box_pole(offset):
    n = 2000
    e = (np.arange(n) + 0.5) / n
    t = e[701] + offset / n
    pv, w = se.box_pv(e, e * (1 - e) / n, t)
    assert pv == pytest.approx(
        0.5 - t + t * (1 - t) * np.log((1 - t) / t), abs=2e-8, rel=0
    )
    assert w == pytest.approx(2 * np.pi * t * (1 - t), abs=5e-10, rel=0)


def test_nonuniform_energy_and_unresolved_thresholds():
    n = 3000
    x = (np.arange(n) + 0.5) / n
    t = 0.237
    e = x * x
    w = 2 * x * e * (1 - e) / n
    pv, width = se.box_pv(e, w, t)
    assert pv == pytest.approx(
        0.5 - t + t * (1 - t) * np.log((1 - t) / t), abs=6e-8, rel=0
    )
    assert width == pytest.approx(2 * np.pi * t * (1 - t), abs=5e-10, rel=0)
    for args in ((e, w, 0.0), (e, w, 1.0), (e, -w, t), (e[::-1], w, t), (e, w[:-1], t)):
        with pytest.raises(ValueError):
            se.box_pv(*args)


@pytest.fixture(scope="module")
def neon():
    r = kl.neutral("Ne", 120)
    yield r
    se.ConvolCache(r._bsp_data).release_shared_banks()


def test_factored_vn_field_including_mixed_blocks(neon):
    kw = dict(cache=se.ConvolCache(neon._bsp_data), potential_mode="VN")
    kappas = (-1, 1, -2, 2, -3)
    ref = mbpt._build_closed_shell_focks(neon, kappas, **kw)
    new = mbpt._build_closed_shell_focks(neon, kappas, factored_exchange=True, **kw)
    for k in kappas:
        np.testing.assert_allclose(new[k][0], ref[k][0], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(new[k][1], ref[k][1])


def test_live_neon_three_diagonal_elements_against_scalar_sum(neon):
    names = kl.LABELS.values()
    poles, counts, gram = se.removal_poles(
        neon, names, lmax=2, ceiling=0.15, continuum=False
    )
    assert gram < 1e-9 and tuple(counts) == (-1, 1, -2, 2, -3)
    for name, r in poles.items():
        shift = mbpt2_orbital_energy_shift(
            neon, name, virtual_kappas=tuple(counts), energy_window_au=0.15
        )
        assert shift == pytest.approx(r.beyond_spherical + r.scalar, abs=1e-9, rel=0)
        assert (
            r.width == 0
            and r.channels == 0
            and r.particle < 0
            and r.closed >= r.scalar > 0
        )


def test_meaningful_hole_labels_and_thresholds(neon):
    for labels in ([], ["absent"], ["1s1/2"] * 2):
        with pytest.raises(ValueError):
            se.removal_poles(neon, labels, lmax=2, ceiling=50.0)
    with pytest.raises(ValueError, match="unresolved"):
        se.removal_poles(neon, ["1s1/2"], lmax=2, ceiling=1.0)
    with pytest.raises(ValueError, match="converged"):
        se.removal_poles(
            replace(neon, converged=False), ["1s1/2"], lmax=2, ceiling=50.0
        )


def test_neon_on_shell_against_standard_exchange_reference(neon):
    data = kl.validate(json.loads((kl.HERE / "kl.json").read_bytes()))
    rows = data["cases"]["Ne"]["120"]["models"]["radial"]["terms_Ha"]
    # Independently generated before switching both neutral and VN exchange
    # contractions. Verify the particle, closed and open terms separately.
    standard = [
        [
            -0.04922503398458841,
            1.3334782624079304,
            -0.0022954962818642743,
            1.3162598061748014,
            0.005015009780691793,
        ],
        [-0.0903084877404158, 0.2056425866666675, 0.0, 0.17816089537665847, 0.0],
        [-0.09021794164158564, 0.20441945781651358, 0.0, 0.17689901781018647, 0.0],
    ]
    poles, _, _ = se.removal_poles(neon, kl.LABELS.values(), lmax=5, ceiling=400.0)
    for (key, label), expected in zip(kl.LABELS.items(), standard, strict=True):
        fields = ("particle", "closed", "open_pv", "scalar", "width")
        np.testing.assert_allclose(
            [getattr(poles[label], k) for k in fields], expected, rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            [rows[key][k] for k in fields], expected, rtol=0, atol=1e-9
        )


@pytest.mark.parametrize(
    "d", [0.0, 1e-12, -1e-12, 0.99e-6, 1.01e-6, -0.99e-6, -1.01e-6]
)
def test_nearest_summand_does_not_jump(d):
    # Unit spectral density on the integer lattice. Reflection of the
    # digamma function independently cancels the cotangent singularity.
    from scipy.special import digamma

    e = np.arange(1.0, 31.0)
    t = 13 + d
    pv, width = se.box_pv(e, np.ones_like(e), t)
    assert pv == pytest.approx(digamma(31 - t) - digamma(t), abs=4e-14, rel=0)
    assert width == pytest.approx(2 * np.pi)
