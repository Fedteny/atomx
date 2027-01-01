"""The reference film is one specimen. Co-doped UV shoulders are excluded."""

import sqlite3

import pytest

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_efg, ce_film, ce_mg


def test_film_supplement(tmp_path):
    path = tmp_path / "film.sqlite"
    data = ce_film.build(path)
    assert {k: r["nm"] for k, r in data.items()} == {"5d1": 458.5, "5d2": 340}
    old = [reader(path) for reader in (ce_mg.read, ce_efg.read)]
    assert len({s["5d2"]["metadata"]["scan_id"] for s in [*old, data]}) == 3
    with spectra.connect(path) as con:
        assert len(list(spectra.find(con))) == len(experimental_spectra.catalog()) + 7
    for row in data.values():
        m = row["metadata"]
        assert m["scan_id"] == "yag-gorbenko-2023-fig3-1"
        assert m["paper_url"] == "https://doi.org/10.3390/ma16051869"
        assert "curve 1" in m["locator"]
        assert m["kind"] == "line" and m["signal"] == "position"
        assert m["x_unit"] == "nm" and m["y_unit"] == "none"
        assert m["conditions"]["growth"] == "LPE"
        assert "Y2.95Ce0.05Al5O12" in m["conditions"]["sample"]
    with pytest.raises(FileExistsError):
        ce_film.build(path)
    with sqlite3.connect(path) as con:
        con.execute(
            "UPDATE spectra SET scan_id='different' WHERE id=?",
            (data["5d2"]["metadata"]["id"],),
        )
    with pytest.raises(ValueError, match="sample or observable"):
        ce_film.read(path)


def test_changed_curve(tmp_path, monkeypatch):
    path = tmp_path / "other.json"
    path.write_bytes(ce_film.FACTS.read_bytes().replace(b"458.5", b"458"))
    monkeypatch.setattr(ce_film, "FACTS", path)
    with pytest.raises(ValueError, match="unreviewed"):
        list(ce_film.records())
