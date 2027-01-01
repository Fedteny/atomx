"""Independent coordinate, bond and dihedral checks for the YAG D2 site."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from docs.branch_physics import ce_cage, ce_host, ce_yag


def test_reference_cube_and_mode_normalization():
    zero = np.zeros(6)
    cube = ce_cage._cage(zero)
    np.testing.assert_allclose(np.linalg.norm(cube, axis=1), 2.34, atol=1e-14, rtol=0)
    length = 2 * 2.34 / np.sqrt(3)
    np.testing.assert_allclose(
        np.sort(pdist(cube)),
        length * np.sqrt(np.repeat([1, 2, 3], [12, 12, 4])),
        atol=1e-14,
        rtol=0,
    )
    modes = np.array([(ce_cage._cage(s) - cube).ravel() for s in np.eye(6)])
    np.testing.assert_allclose(modes @ modes.T, np.eye(6), atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        modes[0], cube.ravel() / (np.sqrt(8) * 2.34), atol=1e-14, rtol=0
    )
    with pytest.raises(ValueError, match="CeO8"):
        ce_cage.oxygen("unknown")


def test_experimental_host_96h_orbit_and_orientation():
    # Independent generation from Phung et al. Table I, experimental YAG.
    *_, xyz = ce_yag.host(
        dict(cell_angstrom=12.0, oxygen_fractional=(-0.0306, 0.0512, 0.15))
    )
    errors = cdist(ce_cage.oxygen("A"), xyz) * ce_host.ANGSTROM
    # Six tabulated coordinates rounded to 1e-4 Å and four copies per seed.
    assert errors.min(axis=1).max() < np.sqrt(6) * 0.00005 / 2


def _angles(points, axis):
    """Two O-Ce-O planes, distinguished by their end of the cross."""
    p = points[points @ axis > 0]
    q = points[points @ axis < 0]
    assert p.shape == q.shape == (2, 3)

    def cosine(a, b):
        return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

    return np.degrees(
        np.arccos([cosine(*p), cosine(*q), abs(cosine(np.cross(*p), np.cross(*q)))])
    )


# Table III of Phung et al. Distances and angles are rounded independently
# of Table IV. Allow half a last place plus the propagated mode rounding.
@pytest.mark.parametrize(
    "model,axial,equatorial",
    [
        ("A", (2.303, 71.7, 35.8), (2.432, 73.7, 23.7)),
        ("B", (2.375, 71.7, 40.2), (2.451, 71.9, 20.7)),
        ("C", (2.390, 72.0, 35.9), (2.474, 73.6, 21.1)),
        ("D", (2.329, 71.9, 37.1), (2.467, 73.7, 22.7)),
        ("E", (2.420, 71.3, 36.6), (2.525, 74.4, 21.6)),
    ],
)
def test_distances_angles_and_site_symmetry(model, axial, equatorial):
    xyz = ce_cage.oxygen(model)
    host = ce_host.geometry(False)[4][:8]
    np.testing.assert_array_equal(cdist(host, xyz).argmin(axis=1), np.arange(8))
    xyz *= ce_host.ANGSTROM
    for points, axis, (length, angle, dihedral) in (
        (xyz[:4], [1, 0, 0], axial),
        (xyz[4:], [0, 1, 1], equatorial),
    ):
        np.testing.assert_allclose(
            np.linalg.norm(points, axis=1), length, atol=0.000562, rtol=0
        )
        np.testing.assert_allclose(
            _angles(points, axis), [angle, angle, dihedral], atol=0.056, rtol=0
        )
    for axis in np.array([[1, 0, 0], [0, 1, 1], [0, 1, -1]]):
        rotation = 2 * np.outer(axis, axis) / (axis @ axis) - np.eye(3)
        assert cdist(xyz @ rotation, xyz).min(axis=1).max() < 1e-13
