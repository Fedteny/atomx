"""Phase conventions, signed ordering and the common Cu potential offset."""

import numpy as np
import pytest

from atomx.constants import BOHR_RADIUS_M
from scripts import cu_k_bare_exchange as bare


def test_well_relative_to_frozen_boundary():
    # A constant shift of field AND offset leaves a square well invariant.
    # Replacing the fixed offset by each field's boundary would make it free.
    k = np.array([0.7, 1.0, 1.8])
    radius = 1.3
    depth = 0.125
    for offset in (-0.25, 0.0):
        d = bare.phases(
            lambda r, v=offset - depth: np.full_like(r, v),
            (),
            offset,
            radius,
            k / (BOHR_RADIUS_M * 1e10),
            55,
            12,
        )
        q = np.sqrt(k**2 + 2 * depth)
        ref = np.arctan2(k * np.sin(radius * q), q * np.cos(radius * q)) - k * radius
        np.testing.assert_allclose(np.sin(d[:, 0] - ref), 0, atol=1e-9, rtol=0)
        assert np.all(d[:, 1] > 0)


def test_signed_short_arc_invariant_to_amplitude_and_phase_branch():
    d = np.array([1.55, -1.55])
    x = {
        "D": np.exp(2j * d),
        "L": 2 * np.exp(2j * (d + [0.4, -0.2] + np.pi)),
        "F": 0.2 * np.exp(2j * (d + [0.1, -0.1] - np.pi)),
    }
    a = bare.shifts(x)
    np.testing.assert_allclose(a["DL"] / 2, [0.4, -0.2])
    np.testing.assert_allclose(a["DF"] / 2, [0.1, -0.1])
    np.testing.assert_allclose(a["LF"] / 2, [-0.3, 0.1])
    with pytest.raises(ValueError, match="antipodal"):
        bare.shifts({**x, "F": -x["D"]})
    with pytest.raises(ValueError, match="undefined"):
        bare.shifts({**x, "D": np.zeros(2)})


def test_window_requires_order_at_all_points_and_radial_resolution():
    x = np.array([0.4, 0.2, 0.1])
    y = np.array([0.1, 0.05, -0.03])
    v = {"DL": x, "DF": y, "LF": y - x}
    lo = np.array([True, True, False])
    result = bare.window(v, v, lo)
    assert result["partial_return"] and result["less_than_half"]
    assert result["relative_rms_DF_DL"] == pytest.approx(0.25)
    assert result["signed_mean_rad"]["LF"] == pytest.approx(-0.225)
    assert not bare.window(v, v, ~lo)["partial_return"]
    uncertain = {"DL": 0.9 * x, "DF": y, "LF": y - 0.9 * x}
    assert not bare.window(v, uncertain, lo)["partial_return"]
    wrong_arc = {**v, "LF": v["LF"] + 2 * np.pi}
    assert not bare.window(wrong_arc, wrong_arc, lo)["partial_return"]
