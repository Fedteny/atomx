"""Independent gates for the Cu scalar crystal, damping and optical inputs."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.io import FortranFile
from scipy.special import spherical_jn, spherical_yn

from atomx.constants import HARTREE_EV
from atomx.scattering.real_space import k_edge_chi, spherical_phases
from scripts import cu_k_fields as fields
from scripts import cu_k_lapw as lapw
from scripts import cu_k_solid as solid
from scripts.cu_k_optical import optical_moments
from scripts.excited_cu_ms import cu_cluster


@pytest.mark.parametrize("n,expected", [(1, [1]), (8, [1, 6, 1]), (16, [1, 12, 3])])
def test_neutral_core_promotion_and_cell(tmp_path, n, expected):
    box, xyz, s = lapw.cell(n)
    assert np.linalg.det(box) == pytest.approx(n / 4)
    assert np.unique(s, return_counts=True)[1].tolist() == expected
    assert np.unique(xyz, axis=0).shape == (n, 3)
    sp = tmp_path / "source.xml"
    sp.write_text(
        '<sp><muffinTin radius="1"/><atomicState n="1" l="0" core="true" occ="2"/><atomicState n="4" l="0" core="false" occ="1"/></sp>'
    )
    lapw.write_input(tmp_path, sp, n)
    states = ET.parse(tmp_path / "input.xml").findall(".//species")
    assert [len(group) for group in states] == ([1, n - 1] if n > 1 else [1])
    for i, group in enumerate(states):
        species = ET.parse(tmp_path / group.get("speciesfile"))
        assert [int(x.get("occ")) for x in species.findall(".//atomicState")] == (
            [1, 2] if i == 0 and n > 1 else [2, 1]
        )


def test_state_record_conventions_and_potential_gate(tmp_path):
    path = tmp_path / "STATE.OUT"
    r = np.linspace(1e-5, lapw.RMT, 7)

    # Four angular channels. Only Y00 contributes to the spherical average.
    def write(step):
        with FortranFile(path, "w") as f:

            def integer(x):
                f.write_record(np.atleast_1d(x).astype("i4"))

            for v in [2026, 0, 1, 4, len(r), 1, len(r)]:
                integer(v)
            f.write_record(r)
            for v in [[2, 2, 2], 3, 0, 1, 0, 16]:
                integer(v)
            for j, vec in enumerate([np.exp(-r), -29 / r, r, -29 / r + r + step]):
                values = np.full((len(r), 4), 999.0)
                values[:, 0] = vec * np.sqrt(4 * np.pi)
                f.write_record(values, np.zeros(8 + 6 * (j == 3)))

    write(0.0)
    x, rho, v = fields.read_state(path, 1)
    np.testing.assert_array_equal(x, r)
    np.testing.assert_allclose(rho[0], np.exp(-r), rtol=1e-14)
    np.testing.assert_allclose(v[0], -29 / r + r, rtol=1e-14)
    write(0.01)
    with pytest.raises(AssertionError):
        fields.read_state(path, 1)


def test_shared_offset_retains_site_contrast():
    def square(r):
        return np.full_like(r, -0.3)

    a = spherical_phases([1.2], square, 2.0, 1)[0]
    b = spherical_phases([1.2], square, 2.0, 1, interstitial_Ha=0.0)[0]
    assert np.max(abs(np.sin(a))) < 1e-9
    assert abs(np.sin(b[0, 0])) > 0.1
    # A gauge shift must preserve the input field, including its floating
    # representation. For 2 Ha the subtraction changes the well by one ulp.
    for shift in (0.25, 2.0):
        c = spherical_phases(
            [1.2],
            lambda r, shift=shift: square(r) + shift,
            2.0,
            1,
            interstitial_Ha=shift,
        )[0]
        reference = spherical_phases(
            [1.2],
            lambda r, shift=shift: (square(r) + shift) - shift,
            2.0,
            1,
            interstitial_Ha=0.0,
        )[0]
        np.testing.assert_array_equal(c, reference)
        if shift == 0.25:
            np.testing.assert_array_equal(b, c)
    with pytest.raises(ValueError, match="interstitial"):
        spherical_phases([1.2], square, 2.0, 1, interstitial_Ha=np.nan)


def test_pair_attenuation_on_every_leg():
    k = np.array([1.1, 2.0])
    d = np.broadcast_to([[0.0, 0.31], [0.44, 0.0]], (2, 2, 2))

    def transmission(p, r):
        return np.exp(-0.13 * p * r)

    a = k_edge_chi([[0, 0, 0], [0, 0, 3]], k, d, leg_factor=transmission)
    t0, t1 = np.expm1(2j * np.array([0.31, 0.44])) / 2
    h = spherical_jn(1, 3 * k) + 1j * spherical_yn(1, 3 * k)
    loop = 3 * t1 * h**2 * np.exp(-0.13 * k * 6)
    np.testing.assert_allclose(
        a.full, (np.exp(0.62j) * loop / (1 - t0 * loop)).real / 3, rtol=0, atol=1e-13
    )
    with pytest.raises(ValueError, match="leg_factor"):
        k_edge_chi([[0, 0, 0], [0, 0, 3]], k, d, leg_factor=lambda p, r: 1 + p * r)


def test_cu_shell_consistency():
    np.testing.assert_array_equal(solid.lattice(2)[0], cu_cluster())
    xyz, s = solid.lattice(10)
    assert np.unique(s, return_counts=True)[1].tolist() == [1, 12, 6, 24, 12, 24]
    assert 5.5 < np.linalg.norm(xyz[-1]) < 6
    a = {
        key: np.full((2, 15), x) for x, key in enumerate(("p_1_0", "p_16_0", "p_16_2"))
    }
    _, d = solid.site_data(a, 10)
    np.testing.assert_array_equal(d[0, :, 5], np.r_[1, 2 * np.ones(12), np.zeros(66)])


def test_on_shell_units_and_no_double_count():
    k = np.array([0.0, 3.0, 9.0])
    q = solid.propagation(k, 0.35)
    assert q["sigma_Ha"][0] == 0
    assert q["electronic"][0] == 0
    np.testing.assert_allclose(
        (q["p"] * solid.BOHR) ** 2 / 2 + q["sigma_Ha"].real,
        (k * solid.BOHR) ** 2 / 2 + 0.35,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        q["core"] * q["p"] * solid.BOHR**2 * 2 * HARTREE_EV, 1.729
    )
    np.testing.assert_allclose(
        q["electronic"] * q["p"] * solid.BOHR**2, -q["sigma_Ha"].imag
    )
    ip = solid.propagation(k, 0.35, poles=([0.4], [1]), interstitial_electrons=0.68)
    assert ip["kf"] ** 3 / (3 * np.pi**2) == pytest.approx(
        0.68 / (lapw.A**3 / 4 - 4 * np.pi * lapw.RMT**3 / 3)
    )
    with pytest.raises(ValueError, match="interstitial"):
        solid.propagation(k, 0.35, interstitial_electrons=0.68)


def test_optical_inverse_moment_and_passivity():
    w = np.linspace(0, 10, 10001)
    eps = 1 - 1 / (w + 0.02j) ** 2
    y = -(1 / eps).imag
    a = optical_moments(w, y, eps)
    assert a["inverse_sum"] == pytest.approx(1 / (1 + 0.02**2), abs=2e-5)
    assert a["effective_electrons"] == pytest.approx(
        lapw.A**3 / (16 * np.pi), rel=0.004
    )
    with pytest.raises(ValueError):
        optical_moments(w, -y, eps)
    with pytest.raises(ArithmeticError):
        optical_moments(w, y * 0, np.ones_like(eps))
