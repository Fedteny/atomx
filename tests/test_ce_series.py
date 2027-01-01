"""One powder absorption series with three refinements and two approximate lines."""

import sqlite3

import pytest

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_film, ce_series


def test_powder_series_is_one_acquisition(tmp_path):
    path = tmp_path / "powder.sqlite"
    data = ce_series.build(path)
    assert {k: r["nm"] for k, r in data.items()} == {"5d1": 460, "5d2": 355}
    assert ce_film.read(path)["5d1"]["nm"] == 458.5
    with spectra.connect(path) as con:
        assert len(list(spectra.find(con))) == len(experimental_spectra.catalog()) + 9
    for v in data.values():
        m = v["metadata"]
        assert m["scan_id"] == "yag-nakamura-2020-fig9"
        assert m["paper_url"] == "https://doi.org/10.1039/D0RA01381A"
        assert m["conditions"]["approximate"] and "Figure 9" in m["locator"]
        assert (
            m["signal"] == "position"
            and m["channel"] == "absorption band from diffuse reflectance"
        )
    with pytest.raises(FileExistsError):
        ce_series.build(path)
    with sqlite3.connect(path) as con:
        con.execute(
            "UPDATE spectra SET channel='excitation' WHERE id=?",
            (data["5d2"]["metadata"]["id"],),
        )
    with pytest.raises(ValueError, match="sample or observable"):
        ce_series.read(path)


def test_unreviewed_refinement(tmp_path, monkeypatch):
    f = tmp_path / "different.json"
    f.write_bytes(ce_series.FACTS.read_bytes().replace(b"12.1034", b"12.103"))
    monkeypatch.setattr(ce_series, "FACTS", f)
    with pytest.raises(ValueError, match="unreviewed"):
        list(ce_series.records())
