"""Reuse changes execution, never the exchange states or the scoring panel."""

import numpy as np
import pytest

from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.convol import ConvolCache
from atomx.numerics.bspline.exchange_reuse import SnapshotExchangeCache
from atomx.numerics.bspline.knots import make_knots
from docs.nist_next import paired, run
from docs.nist_p0 import compare


def grid():
    return prepare_bspline_data(
        make_knots(24, 7, 0.0125, 50.0), 24, 7, kinetic_balance=True
    )


@pytest.mark.parametrize("block", ["pppp", "qqqq", "pqpq", "qpqp"])
def test_exact_reuse_and_invalidation(block):
    g = grid()
    c = SnapshotExchangeCache(g, capacity=2)
    base = ConvolCache(g)
    rng = np.random.default_rng(578)
    x = rng.normal(size=(4, 24))
    y = x if block[0] == block[1] else rng.normal(size=x.shape)
    w = np.array([0.25, 0.0, -0.7, 1e-18])

    def check(k=2):
        expected = base.exchange_from_orbitals(k, block, x, y, w)
        actual = c.exchange_from_orbitals(k, block, x, y, w)
        np.testing.assert_array_equal(actual, expected)
        actual[:] = np.nan

    check()
    x[1, 2] += 1
    check()
    assert (c.hits, c.misses) == (1, 1)
    y[-1, 8] = np.nextafter(y[-1, 8], np.inf)
    check()
    w[0] *= -1
    check()
    check(3)
    assert (c.hits, c.misses) == (1, 4)
    x[1, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        c.exchange_from_orbitals(3, block, x, y, w)


def test_symmetric_and_bilinear_separate_even_with_skipped_row():
    c = SnapshotExchangeCache(grid(), capacity=1)
    x = np.ones((2, 24))
    y = x.copy()
    w = np.array([1.0, 0.0])
    c.exchange_from_orbitals(0, "pppp", x, y, w)
    c.exchange_from_orbitals(0, "pppp", x, y, w, distinct_sources=True)
    c.exchange_from_orbitals(0, "pppp", x, y, w)
    assert (c.hits, c.misses) == (0, 3)
    y[1, 3] += 0.1
    with pytest.raises(ValueError, match="identical"):
        c.exchange_from_orbitals(0, "pppp", x, y, w)
    c.release_shared_banks()
    c.exchange_from_orbitals(0, "pppp", x, x, w)
    assert c.misses == 4


def test_timing_records_are_complete_and_load_guard_is_binding():
    data = compare.read(run.HERE / "speed.json")
    assert data
    for record in data:
        rows = record["runs"]
        assert paired.verify(rows) == record["summary"]
        rows[0]["load1"][0] = 100.0
        assert paired.verify(rows)["controlled_ratio"] is None
        rows[1]["result"]["stats"]["Zn"]["holes"]["L2"]["max_drift_Ha"] = 1.0e-5
        with pytest.raises(ValueError, match="vacancy drift"):
            paired.verify(rows)
