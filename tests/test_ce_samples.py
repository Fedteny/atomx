"""Preserve both the thermal prediction and failures of the experimental gates."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_samples as samples


def read(k):
    return json.loads((samples.HERE / f"ce_{k}.json").read_bytes())


def test_full_chain():
    result = samples.verify()
    assert result == read("samples")
    assert result["load_ok"]
    for col in result["cooling"].values():
        assert 0.28 < col["cold_over_room"] < 0.30
        assert 0.70 < col["room"]["second_fractions"][1] < 0.71
        np.testing.assert_allclose(sum(col["room"]["second_fractions"]), 1)
        assert (
            min(result["area_ratio"].values())
            < col["room"]["ratio"]
            < max(result["area_ratio"].values())
        )


def test_zero_temperature_and_state_identity():
    p = read("light_film")["prediction"]
    d = p["thermal"]
    np.testing.assert_allclose(
        samples.thermal(d, 1)["ratio"], p["ratio"]["dynamic"], atol=1e-13, rtol=0
    )
    for invalid in [0, -1, np.nan]:
        with pytest.raises(ValueError):
            samples.thermal(d, invalid)
    d["lines_cm1"][2][1] += 1
    with pytest.raises(ValueError):
        samples.thermal(d, 295)


@pytest.mark.xfail(
    strict=True, reason="Controlled fresh ABBA is below tenfold in both orders"
)
def test_tenfold():
    assert read("samples")["tenfold"]
