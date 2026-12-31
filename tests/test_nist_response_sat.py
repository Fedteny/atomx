"""Phase, spectator overlap, retarded sign and Ca replay checks."""

import json

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import csf_signature, nonorthogonal_tensor_terms
from atomx.config.csf import enumerate_jj_csfs
from atomx.properties.transitions import kl_satellites as ks
from atomx.properties.transitions.angular import angular_eL
from atomx.properties.transitions.rates import einstein_A_eL
from docs.nist_response import sat


def signatures(j, *configs):
    return [
        csf_signature(c)
        for name in configs
        for c in enumerate_jj_csfs(name)
        if c.total_J2 == j
    ]


@pytest.mark.parametrize("jf", [1, 3])
@pytest.mark.parametrize("singular", [True, False])
def test_e1_against_all_signed_minors(jf, singular):
    # Nonorthogonal s rotations, a singular spectator subblock, and open jj shells.
    bra = signatures(jf, "1s2 2p1", "1s1 2s1 2p1")
    ket = signatures(1, "1s1 2s2", "1s1 2p2")

    def overlap(a, b):
        assert a[1] == b[1]
        if a[1] != -1:
            return float(a == b)
        return (
            ((0.0, 1.0), (0.0, 0.0))[a[0] - 1][b[0] - 1]
            if singular
            else ((0.8, -0.6), (0.6, 0.8))[a[0] - 1][b[0] - 1]
        )

    actual = ks.e1_coefficients(bra, ket, overlap)
    for f, final in enumerate(bra):
        for i, initial in enumerate(ket):
            ref = {
                (a, b): v * angular_eL(b[1], a[1], 1)
                for a, b, v in nonorthogonal_tensor_terms(final, initial, 1, overlap)
            }
            for key in set(actual) | set(ref):
                value = actual[key][f, i] if key in actual else 0.0
                assert value == pytest.approx(ref.get(key, 0.0), abs=1e-12)
    assert any(np.max(abs(m)) > 0.1 for m in actual.values())


def test_wigner_reduction_and_basis_identity():
    a, b = signatures(3, "2p1"), signatures(1, "1s1")
    c = ks.e1_coefficients(a, b, lambda *args: 1.0)
    assert c[(2, -2), (1, -1)][0, 0] == pytest.approx(angular_eL(-1, -2, 1))
    with pytest.raises(ValueError, match="fixed J"):
        ks.e1_coefficients(a + b, b, lambda *args: 1.0)
    with pytest.raises(ValueError, match="matching electron"):
        ks.e1_coefficients(a, signatures(1, "1s1 2s2"), lambda *args: 1.0)
    with pytest.raises(ValueError, match="nonorthogonal CSFs"):
        ks.e1_coefficients(a + a, b, lambda *args: 1.0)


def test_resolvent_preserves_interference_and_total_area():
    # A relative sign reverses which eigenwidth is populated at degeneracy.
    x = np.linspace(2, 8, 91)
    g = np.array([[0.4, 0.2], [0.2, 0.4]])
    for sign in (1, -1):
        z, r = ks.emission_poles([6], [1, 1], [0.2], g, [[1.0], [sign]])
        half = (0.6 + sign * 0.2) / 2
        expected = 2 * half / (np.pi * ((x - 5) ** 2 + half**2))
        assert np.allclose(ks.density(x, z, r), expected, rtol=1e-11)
        assert np.sum(r) == pytest.approx(2.0)
    # Rotation of a real symmetric matrix into the lower eigenbasis cannot
    # change the full response. Unequal widths and energies do not commute.
    d = np.array([[1.0, 0.4], [-0.25, 0.8]])
    w = np.array([[0.7, 0.4], [0.4, 0.6]])
    u = np.array([3.0, 4.0])
    h = np.array([[1.0, 0.12], [0.12, 0.95]])
    e, v = np.linalg.eigh(h)
    z, r = ks.emission_poles(u, e, [0.4, 0.4], v.T @ w @ v, v.T @ d)
    y = ks.density(x, z, r)
    for t, observed in zip(x, y, strict=True):
        direct = sum(
            d[:, i]
            @ np.linalg.solve((t - a + 0.2j) * np.eye(2) + h + 0.5j * w, d[:, i])
            for i, a in enumerate(u)
        )
        assert observed == pytest.approx(-direct.imag / np.pi, rel=1e-10)
    assert min(y) > 0
    assert np.max(abs(r.imag)) > 0.01


def test_reject_advanced_and_indefinite_widths_and_missing_peak():
    with pytest.raises(ValueError, match="positive widths"):
        ks.emission_poles([3], [1, 2], [0.2], [[0.1, 0.2], [0.2, 0.1]], [[1], [1]])
    with pytest.raises(ValueError, match="retarded"):
        ks.density([0], [1 + 0.1j], [1])
    with pytest.raises(ValueError, match="real"):
        ks.emission_poles([3], [2], [0.2], [[0.2]], [[1j]])
    single = ks.emission_poles([4], [1], [0.1], [[0.2]], [[1.0]])
    row, _ = sat.response([single], (1, 2, 5))
    assert list(row["predicted_peaks_eV"]) == ["KL3"]
    assert not sat.line_score(row["predicted_peaks_eV"], {})["resolved"]


def test_no_phase_ablation_and_radiative_frequency_sign():
    # Orthogonal columns distinguish coherent contraction from a sum of squares.
    v = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    m = dict(
        info=dict(center_eV=10.0, halfwidth_eV=1.0),
        matrix=np.array([np.eye(2)]),
        radial=np.array([[1.0, -0.3]]),
    )
    photon = np.array([[9.5, 10.0], [10.3, 10.8]])
    a, b, err = sat.moments(m, v, v, photon)
    scale = 1.0 - 0.3 * (photon - 10)
    assert np.allclose(a, scale * np.eye(2))
    assert np.allclose(b, scale / np.sqrt(2))
    assert err < 1e-12
    with pytest.raises(ArithmeticError, match="outside"):
        sat.moments(m, v, v, photon + 3)


@pytest.fixture(scope="module")
def archive():
    return json.loads((sat.HERE / "sat.json").read_text())


def test_replay_channels_and_inputs(archive):
    assert archive["fixtures"] == sat.FIXTURES
    assert archive["windows_eV"] == pytest.approx(sat.windows_from_reference())
    assert archive["validation"] == sat.score(archive["cases"])
    raw = sat.fixture("nist_next/ca")["cases"]["Ca"]
    for grid, case in archive["cases"].items():
        for h, record in case["states"].items():
            assert raw[grid]["parent"][h]["spinor_sha256"] == record["spinor_sha256"]
            if h != "neutral":
                assert record["ledger_Ha"] == raw[grid]["parent"][h]["absolute_Ha"]
                assert max(record["replay"]) < 1e-8
        for pole in case["states"]["neutral"]["holes"].values():
            assert pole["all_replay_max_eV"] < 1e-8
            assert all(
                c["retained"] == ("4s1/2" not in c["donors"]) for c in pole["channels"]
            )
            for key in ("width_eV", "shift_eV"):
                assert pole[key] == pytest.approx(
                    sum(c[key] for c in pole["channels"] if c["retained"]), abs=1e-12
                )
        for block in case["angular"].values():
            assert max(block["radial_max"], block["cofactor_max"]) < 1e-8


def test_reconstruct_primary_from_signed_amplitudes(archive):
    case = archive["cases"]["200"]
    main = case["spaces"]["3"]
    channels = case["states"]["neutral"]["holes"]
    u, p = np.array(main["upper_eV"]), np.array(main["preparation"])
    assert len(u) == 31 and np.sum(p) == pytest.approx(1.0)
    parts = []
    for h, n in (("L2", 76), ("L3", 121)):
        block = main["lower"][h]
        f, d = np.array(block["lower_eV"]), np.array(block["e1_au"])
        proj = np.array(block["L2_projector_rows"])
        assert d.shape == (n, len(u)) and d.min() < 0 < d.max()
        assert np.allclose(proj @ proj.T, np.eye(len(proj)), atol=1e-10)
        g2, g3 = (channels[j]["width_eV"] for j in ("L2", "L3"))
        gf = g3 * np.eye(n) + (g2 - g3) * (proj.T @ proj)
        gu = np.full_like(u, channels["K"]["width_eV"])
        a = np.array(
            [[einstein_A_eL((x - y) / sat.EV, 1.0, 1, 1) for x in u] for y in f]
        )
        source = d * np.sqrt(a * p)
        assert np.sum(source**2) == pytest.approx(block["coherent_area_s"], rel=1e-11)
        parts.append(ks.emission_poles(u, f, gu, gf, source))
        assert block["direct_relative"] < 1e-8 and block["closure"] < 1e-8
        assert block["E1_rate_change_L1"] > 0.1
    row, _ = sat.response(parts, archive["windows_eV"])
    assert row["predicted_peaks_eV"] == pytest.approx(
        main["curves"]["signed"]["predicted_peaks_eV"], abs=1e-6
    )
    assert archive["validation"]["stable"]


@pytest.mark.xfail(
    strict=True,
    reason="Ca multiroot emission misses NIST absolute-line and old splitting gates",
)
def test_ca_surpasses_both_line_references(archive):
    assert archive["validation"]["accepted"]


def test_partial_radiative_probability_and_identity(archive):
    from atomx.constants import AU_TIME_S

    assert archive["timing"]["rss_bound_MiB"] < 8192
    for case in archive["cases"].values():
        assert len({v["grid_sha256"] for v in case["states"].values()}) == 1
        gamma = case["states"]["neutral"]["holes"]["K"]["width_eV"]
        block = case["spaces"]["3"]
        p = np.array(block["preparation"])
        life = block["partial_lifetime"]
        width = np.array(life["width_eV"])
        lifetime = np.array(life["lifetime_s"])
        assert np.allclose(
            lifetime * (width + gamma) / (sat.EV * AU_TIME_S), 1.0, rtol=1e-10
        )
        assert life["yield_integral"] == pytest.approx(
            p @ (width / (width + gamma)), rel=1e-10
        )
        assert 0 < life["yield_direct"] < 1
        assert p @ width == pytest.approx(
            block["curves"]["signed"]["area_s"] * sat.EV * AU_TIME_S, rel=1e-10
        )
        for k, e in life["curve"]["predicted_peaks_eV"].items():
            assert life["peak_shifts_eV"][k] == pytest.approx(
                e - block["curves"]["signed"]["predicted_peaks_eV"][k], abs=1e-9
            )


@pytest.mark.xfail(
    strict=True, reason="KL3 peak is sensitive to the missing partial radiative width"
)
def test_auger_only_peaks_insensitive_to_lifetime(archive):
    assert archive["cases"]["200"]["spaces"]["3"]["partial_lifetime"]["stable"]
