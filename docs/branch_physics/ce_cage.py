"""D2 oxygen cages around Ce in YAG, including angular distortions.

Phung, Barandiarán & Seijo, doi:10.1007/s00214-015-1639-1, Tables II
(structure labels) and IV (Y3Al5O12:Ce, S1 through S6 in angstrom).
Use their common 2.34 Å cube with S1. The alternative d_cube already
contains S1. Mode definitions are in Seijo & Barandiarán, arXiv:1203.5391,
Table I. Only first-shell geometry is transported to the host.
"""

import numpy as np
from scipy.spatial.distance import cdist

from atomx.constants import BOHR_RADIUS_M

_MODES = {
    "A": (-0.0019, -0.2094, 0.0156, -0.1018, 1.0099, -0.1613),
    "B": (0.1166, -0.1572, -0.0493, -0.0794, 1.0409, -0.3098),
    "C": (0.1830, -0.1537, 0.0293, -0.0999, 0.9954, -0.2279),
    "D": (0.0805, -0.2295, 0.0213, -0.1064, 1.0272, -0.2044),
    "E": (0.2924, -0.1821, 0.0294, -0.1512, 1.0315, -0.2221),
}


def _cage(modes):
    """Invert the six orthonormal modes, then generate both four-site orbits."""
    # Each seed specifies four sites, hence the 1/sqrt(4) factor.
    s1, s2, s3, s4, s5, s6 = np.asarray(modes) / 2
    r = np.sqrt(2.0)
    stretch = np.array([s1 + s2, s1 - s2])
    bend = np.array([s3 + s4, s3 - s4])
    height = 2.34 / np.sqrt(3)
    xa, ye = r * height + (r * stretch - bend) / np.sqrt(6)
    za, ze = height + (stretch + r * bend) / np.sqrt(6)
    ya, xe = (s6 - s5) / r, (s6 + s5) / r
    seeds = np.array([[xa, ya, za], [xe, ye, ze]])
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    # x along the Al-Ce-Al chain, y and z along the face diagonals.
    # The handedness and orientation reproduce the undoped 96h orbit (A).
    axes = np.array([[1.0, 0.0, 0.0], [0.0, -1 / r, -1 / r], [0.0, 1 / r, -1 / r]])
    return (seeds[:, None, :] * signs).reshape(8, 3) @ axes


def oxygen(model):
    """Absolute O positions in bohr, in ce_host.geometry(False) site order.

    A is the literature experimental parent. B (embedded wave function)
    and C (periodic PW91+U) relax only CeO8 within that parent. D is the
    PW91 parent. E takes CeO8 from a fully relaxed PW91+U calculation.
    C and E used Ueff = 6 eV on Ce in the structure calculation. D uses
    Table IV consistently with Table III. Its coordinates differ by up to
    0.007 Å from generating the 96h orbit with Table I PW91 parameters.
    """
    from docs.branch_physics import ce_host

    if model not in _MODES:
        raise ValueError("expected a CeO8 structure A, B, C, D or E")
    xyz = _cage(_MODES[model]) / (BOHR_RADIUS_M * 1e10)
    # The centered host orders equal-radius sites by floating-point norms.
    # Match positions, without rotating or reflecting the cage.
    reference = ce_host.geometry(False)[4][:8]
    order = cdist(reference, xyz).argmin(axis=1)
    if len(np.unique(order)) != 8:
        raise ValueError("CeO8 positions do not map uniquely to the host sites")
    return xyz[order]
