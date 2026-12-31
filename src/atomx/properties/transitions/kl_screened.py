"""Leading screened self-energy in an external spherical-shell nuclear field.

Artemyev et al., Phys. Rev. A 71, 062104 (2005), arXiv:physics/0501079,
Table II and Eqs. (60)–(63), (69), (70). The published two-electron matrix
includes the vertex and both reducible and irreducible terms, summed. This
module does not calculate the individual loop diagrams. There is no VP,
two-photon exchange or independent-electron SE in the matrix.

No effective charge, interpolation, relaxed-orbital or neutral-atom API.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from atomx.constants import ALPHA, HARTREE_EV

# Ordered diagonal in jj coupling followed by the signed J=1 odd entry.
# The LS rows (triplet, singlet) are [[sqrt(2),-1],[1,sqrt(2)]]/sqrt(3)
# in the nonrelativistic limit. This fixes the relative phase, Eq. (4).
ORDER = (
    "1s1s_0",
    "1s2s_0",
    "1s2s_1",
    "1s2p1/2_0",
    "1s2p1/2_1",
    "1s2p3/2_1",
    "1s2p3/2_2",
    "odd_J1_offdiagonal",
)
SOURCE = "https://arxiv.org/pdf/physics/0501079"
PDF_SHA256 = "41b44b79ddba94b604016d71e6a786ddd1cc11f3f943633c3870337ef8ee4c4b"

# Z -> (rms fm from Table VII, F and uncertainties from Table II).
_ROWS = {
    12: (
        3.057,
        "-2.2139(8) -0.4841(5) -0.3031(5) -0.0917(6) -0.0691(6) -0.0556(7) -0.1350(7) 0.0533(2)",
    ),
    14: (
        3.123,
        "-2.0543(6) -0.4519(4) -0.2821(4) -0.0845(5) -0.0646(5) -0.0537(6) -0.1266(6) 0.0490(1)",
    ),
    16: (
        3.263,
        "-1.9217(3) -0.4248(3) -0.2646(3) -0.0783(4) -0.0605(4) -0.0517(4) -0.1197(4) 0.04559(5)",
    ),
    18: (
        3.427,
        "-1.8097(3) -0.4021(3) -0.2496(3) -0.0733(2) -0.0571(2) -0.0501(2) -0.1137(2) 0.04266(3)",
    ),
    20: (
        3.478,
        "-1.7137(3) -0.3828(3) -0.2368(3) -0.0693(1) -0.0544(1) -0.0488(2) -0.1086(2) 0.04013(3)",
    ),
    30: (
        3.928,
        "-1.3888(2) -0.3194(2) -0.1930(2) -0.0581(1) -0.0470(1) -0.0452(2) -0.0913(2) 0.03146(2)",
    ),
    40: (
        4.270,
        "-1.2112(1) -0.2879(1) -0.1685(1) -0.05588(7) -0.04542(7) -0.0442(1) -0.0817(1) 0.02639(2)",
    ),
    50: (
        4.655,
        "-1.1134(1) -0.2746(1) -0.1547(1) -0.05963(8) -0.04784(8) -0.0449(1) -0.0761(1) 0.02312(2)",
    ),
    60: (
        4.914,
        "-1.0679(1) -0.2744(1) -0.1478(1) -0.06871(6) -0.05371(6) -0.0465(1) -0.0729(1) 0.02087(1)",
    ),
    70: (
        5.317,
        "-1.06281(5) -0.28559(5) -0.14670(5) -0.08394(5) -0.06349(5) -0.04896(7) -0.07136(7) 0.019257(8)",
    ),
    80: (
        5.467,
        "-1.09510(3) -0.30916(3) -0.15096(3) -0.10779(2) -0.07864(2) -0.05197(7) -0.07091(7) 0.018047(6)",
    ),
    83: (
        5.533,
        "-1.11237(2) -0.31903(2) -0.15336(2) -0.11728(2) -0.08463(2) -0.05294(7) -0.07094(7) 0.017741(5)",
    ),
    90: (
        5.802,
        "-1.16760(2) -0.34804(2) -0.16122(2) -0.14526(1) -0.10222(1) -0.05530(7) -0.07130(7) 0.017104(3)",
    ),
    92: (
        5.860,
        "-1.18776(2) -0.35814(2) -0.16413(2) -0.15515(1) -0.10841(1) -0.05600(7) -0.07148(7) 0.016939(3)",
    ),
    100: (
        5.857,
        "-1.29293(2) -0.40917(2) -0.17942(2) -0.20688(3) -0.14073(3) -0.05881(7) -0.07250(7) 0.016343(3)",
    ),
}
CHARGES = tuple(_ROWS)


@dataclass(frozen=True)
class ScreenedSE:
    """One tabulation point. The matrix and its errors are in units of F."""

    z: int
    rms_fm: float
    f: tuple[float, ...]
    uncertainty: tuple[float, ...]

    @property
    def matrix_eV(self):
        """Packed signed correction in ORDER. One unit of F = (Zα)^3 Ha."""
        return np.array(self.f) * (self.z * ALPHA) ** 3 * HARTREE_EV


def spherical_shell(z: int) -> ScreenedSE:
    """Return a published, unscaled point. Reject missing nuclear charges."""
    if not isinstance(z, Integral) or z not in _ROWS:
        raise ValueError("require a tabulated integer nuclear charge")
    rms, row = _ROWS[z]
    values, uncertainties = [], []
    for col in row.split():
        val, err = col[:-1].split("(")
        values.append(float(val))
        uncertainties.append(int(err) * 10.0 ** (-len(val.split(".")[1])))
    return ScreenedSE(int(z), rms, tuple(values), tuple(uncertainties))


def _packed(values):
    v = np.asarray(values)
    if (
        v.shape != (len(ORDER),)
        or v.dtype.kind not in "iuf"
        or not np.isfinite(v).all()
    ):
        raise ValueError("require eight finite real entries in jj ORDER")
    return v.astype(float)


def he_like_levels(matrix_eV):
    """Signed energies and branch weights from a *total* He matrix in ORDER.

    Input is relative to the common H-like 1s threshold in eV. The first
    seven outputs remain in ORDER, except entries 4,5 are the lower (y)
    and upper (w) mixed eigenvalues. Weights refer to 1s2p1/2, not rates.
    """
    v = _packed(matrix_eV)
    block = np.array([[v[4], v[7]], [v[7], v[5]]])
    energy, basis = np.linalg.eigh(block)
    if energy[0] == energy[1]:
        raise ValueError("degenerate J=1 doublet has no unique branch weights")
    v[4:6] = energy
    return v[:7], basis[0] ** 2


def closed_core_trace(f):
    """Li-like 1s²-v interaction for v=(2s,2p1/2,2p3/2) in the input units.

    Eq. (70) uses the *unmixed* diagonal interaction. J=1 eigenvalues
    cannot be substituted into this angular trace.
    """
    _, s0, s1, p0, p1, q1, q2, _ = _packed(f)
    return np.array([(s0 + 3 * s1) / 2, (p0 + 3 * p1) / 2, (3 * q1 + 5 * q2) / 4])


def one_s_pair_subset(f):
    """K, L2, L3 one-hole energies with only pairs involving 1s retained.

    Reference occupations before removal are 1s² 2s² 2p⁶. Each L vacancy
    deletes one closed-core trace. A K vacancy deletes the entire 1s²
    pair and half of all 1s-v pairs, by spherical symmetry. The output
    uses the input units. Missing L-L pairs preclude a full line shift.
    """
    v = _packed(f)
    a = closed_core_trace(v)
    total = float(a @ [2, 2, 4])
    return np.r_[total / 2, v[0] + total - a[1:]]
