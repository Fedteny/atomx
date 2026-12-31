"""Fixed He I observations for external checks after solving. See observations.md."""

from dataclasses import dataclass
from math import isfinite, pi
from types import MappingProxyType

from atomx.constants import CODATA


@dataclass(frozen=True)
class Observation:
    """Absolute published uncertainty, propagated linearly for unit conversions."""

    value: float
    uncertainty: float
    unit: str
    url: str
    method: str

    def __post_init__(self) -> None:
        if not all(isfinite(x) and x > 0 for x in (self.value, self.uncertainty)):
            raise ValueError(
                "He I measurements and uncertainties must be positive and finite"
            )
        if not self.url.startswith("https://") or not self.method or not self.unit:
            raise ValueError("Missing source, method or unit for He I measurement")


def _ixs(value: float, uncertainty: float) -> Observation:
    return Observation(
        value,
        uncertainty,
        "1",
        "https://doi.org/10.1038/srep18350",
        "Xu et al. (2015), IXS normalized to calculated 2p f, Eq. (12) and Table 1",
    )


# Ground-state absorption f summed over final M. Keys denote n in 1s np 1P1.
HE_F = MappingProxyType(
    {
        2: Observation(
            0.273,
            0.011,
            "1",
            "https://doi.org/10.1103/PhysRev.183.81",
            "Fry & Williams (1969), f inferred by the authors from the Hanle lifetime",
        ),
        3: _ixs(0.0740, 0.0020),
    }
)
HE_F_HIGH = MappingProxyType({4: _ixs(0.0294, 0.0008), 5: _ixs(0.0155, 0.0006)})

# These two measurements share their normalization and cannot validate the TRK sum.
HE_F_TRK = MappingProxyType(
    {
        n: Observation(
            f,
            0.05 * f,
            "1",
            "https://doi.org/10.1088/0953-4075/23/18/002",
            "Chan et al. (1990), TRK-normalized dipole (e,e), Table 1, estimated 5%",
        )
        for n, f in ((2, 0.280), (3, 0.0741))
    }
)

_si = CODATA["2022"]
_ev_per_mhz = 1e6 * _si["_hplanck"] / _si["_e"]
_comb = "https://arxiv.org/abs/1109.3228"
HE_E_HIGH = MappingProxyType(
    {
        n: Observation(
            mhz * _ev_per_mhz,
            err * _ev_per_mhz,
            "eV",
            _comb,
            f"4He, XUV frequency comb, ground state to 1s {n}p singlet P1",
        )
        for n, mhz, err in ((4, 5_740_806_993, 10), (5, 5_814_248_672, 6))
    }
)
HE_IP = Observation(
    5_945_204_212 * _ev_per_mhz,
    6 * _ev_per_mhz,
    "eV",
    _comb,
    "4He, XUV 4p and 5p frequency comb with calculated excited-state binding",
)

# A_epsilon/R = 4 pi a0^3 alpha_au / (3 k_B). Report the PTB measurement
# uncertainty alone, using the same fixed CODATA unit for both endpoints.
_alpha_per_ratio = 3 * _si["_k"] / (4 * pi * _si["_a0"] ** 3)
HE_ALPHA = Observation(
    6.221140e-8 * _alpha_per_ratio,
    0.000012e-8 * _alpha_per_ratio,
    "a.u.",
    "https://doi.org/10.1088/1681-7575/aa950a",
    "4He, PTB-17 dielectric gas thermometry A_epsilon/R, converted to static alpha",
)

# Only compare to a matched photoionization calculation including matrix elements.
HE_PES_R31_80EV = Observation(
    0.018,
    0.002,
    "1",
    "https://escholarship.org/content/qt3tf3w3d2/qt3tf3w3d2.pdf#page=19",
    "Lindle et al., LBL-15094 p. 15, He+ n=3 to 1s photoionization cross-section ratio at 80 eV",
)
