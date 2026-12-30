"""Debye limits and independent Cu K path checks, without a FEFF installation."""

import hashlib
import zipfile

import numpy as np
import pytest
from scipy import constants
from scipy.special import sici

from atomx.scattering.debye import correlated_debye_msrd as pair
from atomx.scattering.debye import correlated_debye_path_msrd as path
from scripts import cu_k_feff as feff
from scripts import cu_k_temperature as temperature
from scripts import excited_cu_score as protocol

R = 3.615 / np.sqrt(2)
KD = (6 * np.pi**2 * 4 / 3.615**3) ** (1 / 3)
SCALE = 3 * constants.hbar**2 * 1e20 / (63.546 * constants.u * constants.k * 343)


def test_zero_point_and_coincident_site_limits():
    r = np.array([[R, 2 * R], [8 * R, R]])
    u = KD * r
    expected = SCALE * (0.5 - (1 - np.cos(u)) / u**2)
    np.testing.assert_allclose(pair(r, temperature_K=0), expected, rtol=2e-8)
    assert pair(0.0) == 0.0
    assert pair(R) > pair(R, temperature_K=0) > 0
    tiny = 1e-10
    assert pair(tiny, temperature_K=0) == pytest.approx(
        SCALE * (KD * tiny) ** 2 / 24, rel=2e-8, abs=0
    )


def test_high_temperature_and_mass_scaling():
    t = 343 * 1e5
    u = KD * R
    classical = SCALE * (2 * t / 343) * (1 - sici(u)[0] / u)
    assert pair(R, temperature_K=t) == pytest.approx(classical, rel=2e-8)
    assert pair(R, mass_u=2 * 63.546) == pytest.approx(pair(R) / 2)


def test_focused_reversed_and_repeated_paths():
    a = np.array([1.0, 2.0, 3.0])
    b = a + [R, 0, 0]
    c = a + [2 * R, 0, 0]
    d = a + [R / 2, R * np.sqrt(3) / 2, 0]
    assert path([a, b]) == pytest.approx(pair(R))
    assert path([a, b, c]) == pytest.approx(pair(2 * R))
    assert path([a, b, a, b]) == pytest.approx(4 * pair(R))
    assert path([a, b, d]) == pytest.approx(9 * pair(R) / 8)
    assert path([a, b, c, d]) == pytest.approx(path([a, d, c, b]))


def test_feff10_first_shell_and_triangle_units():
    # 13-atom DEBYE 293 343, feff.bin v03 rnrmav in bohr. See thermal.md.
    conditions = dict(
        mass_u=63.55, density_A3=3 / (4 * np.pi * (2.965620 * 0.529177249) ** 3)
    )
    xyz = 1.8075 * np.array([[0, 0, 0], [0, -1, 1], [-1, 0, 1]])
    assert path(xyz[:2], **conditions) == pytest.approx(0.00667, abs=1e-5)
    assert path(xyz, **conditions) == pytest.approx(0.00750, abs=1e-5)
    assert pair(R) == pytest.approx(0.00744355171, rel=2e-8)


@pytest.mark.parametrize(
    "r,params",
    [
        (-1, {}),
        (1j, {}),
        (np.inf, {}),
        (R, {"temperature_K": -1}),
        (R, {"theta_K": 0}),
        (R, {"mass_u": -1}),
        (R, {"density_A3": np.nan}),
    ],
)
def test_invalid_parameters(r, params):
    with pytest.raises(ValueError):
        pair(r, **params)


@pytest.mark.parametrize(
    "vertices", [np.zeros((2, 2)), np.zeros((1, 3)), np.zeros((2, 3))]
)
def test_invalid_path(vertices):
    with pytest.raises(ValueError):
        path(vertices)


def test_matched_feff_controls():
    cold, warm, extended, scf = map(feff.feff_input, feff.CASES)
    assert cold == protocol.feff_input()
    assert warm == cold.replace("POTENTIALS", "DEBYE 293 343\nPOTENTIALS")
    assert scf.replace("SCF 5.0 0\n", "") == extended
    atoms = extended.split("ATOMS\n")[1].split("END")[0]
    table = np.loadtxt(atoms.splitlines(), usecols=(0, 1, 2, 3))
    np.testing.assert_array_equal(table[0], 0)
    np.testing.assert_array_equal(table[1:, 3], 1)
    xyz = table[:, :3]
    np.testing.assert_array_equal(xyz[1:13], protocol.NEIGHBORS)
    assert np.unique(xyz, axis=0).shape == (79, 3)
    half_units = xyz / 1.8075
    np.testing.assert_allclose(half_units, np.rint(half_units))
    assert np.all(np.rint(half_units).sum(axis=1) % 2 == 0)
    assert np.max(np.linalg.norm(xyz, axis=1)) <= 6


@pytest.mark.parametrize("error", [None, "digest", "E0", "Energy shift", "k power"])
def test_temperature_series(tmp_path, monkeypatch, error):
    np.testing.assert_array_equal(
        temperature.T, [11, 50, 100, 150, 175, 200, 225, 250, 275, 293]
    )
    assert temperature.MEMBERS[-1] == protocol.MEMBER
    assert temperature.DIGESTS[-1] == protocol.DIGEST
    archive = tmp_path / "foil.zip"
    hashes = []
    with zipfile.ZipFile(archive, "w") as z:
        for t in temperature.T:
            header = "# E0 = 8981.0\n# Energy shift = 0\n# k power = 2.0\n"
            if error and t == 175:
                header = header.replace(f"{error} = ", f"{error} = 1")
            raw = (header + f"3 {t + 3}\n9 {t + 9}\n").encode()
            hashes.append(hashlib.sha256(raw).hexdigest())
            if error == "digest" and t == 175:
                raw += b"\n"
            z.writestr(f"Cu/Cu_foil_{t:03}K_Cu_K-edge.dat", raw)
    monkeypatch.setattr(temperature, "DIGESTS", tuple(hashes))
    if error:
        with pytest.raises(ValueError, match="175K"):
            temperature.targets(archive)
    else:
        np.testing.assert_allclose(
            temperature.targets(archive), temperature.T[:, None] + protocol.GRID
        )
