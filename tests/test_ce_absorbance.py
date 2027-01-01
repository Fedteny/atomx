"""Film position and intensity come from one acquisition."""

import json
import sqlite3

import numpy as np
import pytest

from docs.branch_physics import ce_weight as weight
from scripts.experimental_sources import ce_absorbance as obs
from scripts.experimental_sources import ce_film


def test_measurement_and_weight(tmp_path):
    path = tmp_path / "trace.sqlite"
    meta, x, y = obs.build(path)
    assert meta["scan_id"] == "yag-gorbenko-2023-fig3-1"
    assert meta["conditions"]["figure_sha256"] == obs.ORIGINAL
    assert meta["scan_id"] == ce_film.read(path)["5d2"]["metadata"]["scan_id"]
    assert meta["axis"] == "wavelength" and meta["kind"] == "curve"
    assert len(x) == 56 and np.all(np.diff(x) > 0) and min(y) > 0
    assert obs.calibration(255, 953) == (200, 1)
    assert obs.calibration(1870, 635) == (600, 10)
    r = weight.report(path)
    assert r == json.loads((weight.HERE / "ce_weight.json").read_bytes())
    chord = r["backgrounds"]["chord"]
    assert chord["ratio"] == pytest.approx(0.18339640204153)
    assert [v["points"] for v in chord["bands"]] == [23, 13]
    assert 0 < chord["bands"][1]["negative"] < chord["bands"][1]["signed"]
    assert (
        r["backgrounds"]["lower_endpoint"]["ratio"]
        > chord["ratio"]
        > max(r["prediction"].values())
    )
    with sqlite3.connect(path) as con:
        con.execute("UPDATE spectra SET scan_id='other' WHERE id=?", (meta["id"],))
    with pytest.raises(ValueError):
        obs.read(path)


def test_signed_integral_in_wavenumber():
    # Equal wavenumber intervals of 5000. The middle segment crosses zero.
    nm = 1e7 / np.array([25000.0, 20000.0, 15000.0, 10000.0])
    y = np.array([5.0, 7.0, 4.0, 5.0])
    a = weight.area(nm, y, (400, 1000))
    assert a["signed"] == pytest.approx(5000.0)
    assert a["negative"] == pytest.approx(5000.0 * (0.5 + 1 / 6))
    with pytest.raises(ValueError):
        weight.area(nm, y, (350, 1000))
    with pytest.raises(ValueError):
        weight.area(nm[::-1], y, (400, 900))
    with pytest.raises(ValueError):
        weight.ratio(
            dict(
                bands_cm1=[22000, 31000, 32000, 40000, 50000],
                oscillator_strength=[1.0] * 5,
            )
        )


def test_unreviewed_measurement(tmp_path, monkeypatch):
    path = tmp_path / "other.csv"
    path.write_bytes(obs.TABLE.read_bytes() + b"\n")
    monkeypatch.setattr(obs, "TABLE", path)
    with pytest.raises(ValueError, match="unreviewed film"):
        obs.curve()
