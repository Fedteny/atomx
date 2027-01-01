"""Analytic Ce:YAG dipole-response probes independent of absorption data."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.constants import BOHR_RADIUS_M
from atomx.properties.transitions.la_radial import ewald
from docs.branch_physics import ce
from docs.branch_physics import ce_yag as yag

# P and Q proportional to r, giving a normalized radial measure 3 r² dr/8.
T = np.array([0.0, 0.0, 2.0, 2.0])
BSP = dict(t=T, tp=T, ks=2, ns=2)
ORBS = {key: (np.array([0.0, 1.0]), np.array([0.0, 0.5])) for key in ce.KEYS}


def test_yag_geometry_and_removed_charges():
    inputs = json.loads(Path(yag.__file__).with_name("ce_lines.json").read_text())[
        "yag"
    ]
    a, x, q, cage = yag.host(inputs)
    assert len(x) == 160 and q.sum() == 0
    assert np.count_nonzero((x == 0).all(axis=1)) == 1
    radii = np.sort(np.linalg.norm(cage, axis=1)) * BOHR_RADIUS_M * 1e10
    np.testing.assert_allclose(
        radii, [2.30578906] * 4 + [2.44330703] * 4, atol=1e-8, rtol=0
    )
    # Independent single-omission Ewald against simultaneous omission and
    # analytic restoration of the other seven neighbours.
    actual = yag._local_field(a, x, q, cage, 0.18, 6.0, 1.0e-4)
    for i in (0, 4):
        ref = ewald([a] * 3, x, q, [cage[i]], 0.16, 50.0, 7.0)
        delta = 5.0e-5 * np.eye(3)
        expected = (ref.at(cage[i] - delta) - ref.at(cage[i] + delta)) / 1.0e-4
        np.testing.assert_allclose(actual[i], expected, atol=2.0e-9, rtol=0)


@pytest.mark.parametrize("R", [0.85, 2.7])
def test_response_dipole_penetration_and_energy_zero(R):
    site = np.array([[0.0, 0.0, R]])
    sigma = yag._self_energy(ORBS, BSP, site, 1.0, 20)
    assert np.linalg.eigvalsh(sigma).max() < 0
    assert abs(sigma - np.diag(np.diag(sigma))).max() > 1e-4
    # Highest 5d5/2 component has <P2> = -2/7. Outside the ligand
    # the rank-one electric field has squared norm 1/r^4, independent of angle.
    inner = min(2.0, R) ** 5 / (5 * R**6)
    outer = max(1 / R - 0.5, 0.0) / 2
    np.testing.assert_allclose(
        sigma[-1, -1], -3 / 8 * (inner * 5 / 7 + outer), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        np.trace(sigma) / 24, -3 / 8 * (inner + outer), atol=1e-13, rtol=0
    )
    # In a full shell the static derivative leaves only the monopole.
    # The potential at the charge centre must cancel identically for r<R.
    cross = yag._static_response(ORBS, BSP, site, np.array([[0.0, 0.0, 1.0]]), 1e-5, 20)
    expected = -max(1 - R**3 / 8, 0.0) / R**2
    np.testing.assert_allclose(np.trace(cross) / 24, expected, atol=1e-9, rtol=0)


def test_response_zero_and_passivity():
    site = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(
        yag._self_energy(ORBS, BSP, site, 0.0, 16), 0.0, atol=1e-13
    )
    np.testing.assert_allclose(
        yag._static_response(ORBS, BSP, site, 0.0 * site, 1.0e-4, 16), 0.0, atol=1.0e-11
    )
    with pytest.raises(ValueError, match="polarizability"):
        yag._self_energy(ORBS, BSP, site, -1.0, 16)
    with pytest.raises(ValueError, match="ce.solve"):
        yag.compare(ORBS, BSP, np.zeros(20))


def test_outer_harmonics_use_the_electron_sign_and_exclude_the_center():
    # On the unit sphere the local O8 field is regular. Its explicit
    # removal and the independent Ewald value at r=0 must give the same
    # remainder by the mean-value property of a harmonic function.
    from atomx.constants import HARTREE_CM1

    inputs = json.loads(Path(yag.__file__).with_name("ce_lines.json").read_text())[
        "yag"
    ]
    a, x, q, cage = yag.host(inputs)
    b = yag._project_outer(a, x, q, cage, np.full(8, -2.0), 0.18, 6.0, 1.0, 12)
    origin = ewald([a] * 3, x, q, [ce.SITE], 0.16, 50.0, 7.0).at(np.zeros((1, 3)))[0]
    expected = -origin - np.sum(2.0 / np.linalg.norm(cage, axis=1))
    np.testing.assert_allclose(b[0, 0] / HARTREE_CM1, expected, atol=1e-12, rtol=0)
    # D2 has no invariant polar vector.
    np.testing.assert_allclose([b[1, m] for m in (-1, 0, 1)], 0.0, atol=1e-8)


def test_rotation_reverses_complex_phase_but_preserves_the_energy():
    # Rotate by pi/2 around z. A q tensor component acquires exp(-iq*pi/2).
    h = yag._self_energy(ORBS, BSP, np.array([[0.5, 0.7, 1.1]]), 1.0, 20)
    g = yag._self_energy(ORBS, BSP, np.array([[-0.7, 0.5, 1.1]]), 1.0, 20)
    phases = np.exp(-0.25j * np.pi * np.array([m2 for _, _, m2 in ce.SPIN]))
    assert abs(h.imag).max() > 1.0e-4
    np.testing.assert_allclose(
        g, phases[:, None] * h * phases.conj(), atol=1.0e-13, rtol=0
    )
