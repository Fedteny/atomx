"""Published He I inputs and the unit conventions used by the GW comparison."""

from dataclasses import replace
from math import pi

import pytest

from docs.gw_dyson.observations import (
    HE_ALPHA,
    HE_E_HIGH,
    HE_F,
    HE_F_HIGH,
    HE_F_TRK,
    HE_IP,
    HE_PES_R31_80EV,
)


def test_resolved_absorption_and_calibration_groups():
    assert set(HE_F) == set(HE_F_TRK) == {2, 3}
    assert set(HE_F_HIGH) == set(HE_E_HIGH) == {4, 5}
    f = HE_F | HE_F_HIGH
    assert [(f[n].value, f[n].uncertainty) for n in range(2, 6)] == [
        (0.273, 0.011),
        (0.0740, 0.0020),
        (0.0294, 0.0008),
        (0.0155, 0.0006),
    ]
    assert all(line.unit == "1" for line in f.values())
    assert f[2].url != f[3].url == f[4].url == f[5].url
    assert "calculated 2p" in f[3].method
    assert HE_F_TRK[2].url == HE_F_TRK[3].url
    assert "TRK" in HE_F_TRK[2].method
    assert sum(line.value for line in HE_F_TRK.values()) == pytest.approx(0.3541)
    assert sum(line.uncertainty for line in HE_F_TRK.values()) == pytest.approx(
        0.017705
    )


def test_comb_mhz_round_trip_and_ionization_limit():
    assert HE_E_HIGH[4].value < HE_E_HIGH[5].value < HE_IP.value
    mhz_per_ev = 1.602176634e-19 / 6.62607015e-34 / 1e6
    for line, mhz, error in (
        (HE_E_HIGH[4], 5_740_806_993, 10),
        (HE_E_HIGH[5], 5_814_248_672, 6),
        (HE_IP, 5_945_204_212, 6),
    ):
        assert line.unit == "eV"
        assert line.url == HE_IP.url
        assert line.value * mhz_per_ev == pytest.approx(mhz, rel=1e-14)
        assert line.uncertainty * mhz_per_ev == pytest.approx(error, rel=1e-14)


def test_ptb_dielectric_measurement_in_si():
    assert HE_ALPHA.unit == "a.u."
    # Reverse the conversion to A_epsilon/R independently of atomx's default units.
    factor = 4 * pi * (5.29177210544e-11) ** 3 / (3 * 1.380649e-23)
    assert HE_ALPHA.value * factor == pytest.approx(6.221140e-8, rel=1e-14, abs=0)
    assert HE_ALPHA.uncertainty * factor == pytest.approx(1.2e-13, rel=1e-14, abs=0)


def test_photoelectron_ratio_in_percent():
    assert HE_PES_R31_80EV.unit == "1"
    assert "80 eV" in HE_PES_R31_80EV.method
    assert 100 * HE_PES_R31_80EV.value == pytest.approx(1.8)
    assert 100 * HE_PES_R31_80EV.uncertainty == pytest.approx(0.2)


@pytest.mark.parametrize(
    "bad", [{"value": float("nan")}, {"uncertainty": 0}, {"url": ""}]
)
def test_invalid_observations_rejected(bad):
    with pytest.raises(ValueError):
        replace(HE_IP, **bad)
