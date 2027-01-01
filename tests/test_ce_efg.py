"""Audit the one EFG reference specimen and both earlier catalogs."""

import hashlib
import sqlite3

import pytest

from atomx.reference_data import spectra
from scripts import experimental_spectra
from scripts.experimental_sources import ce_efg, ce_mg


def test_external_group_replays_without_mutating_other_sources(tmp_path):
    path = tmp_path / "supplements.sqlite"
    sample = ce_efg.build(path)
    assert {k: v["nm"] for k, v in sample.items()} == {"5d1": 450, "5d2": 340}
    lines = [row["metadata"] for row in sample.values()]
    (scan,) = {m["scan_id"] for m in lines}
    old = ce_mg.read(path)
    assert scan != old["5d2"]["metadata"]["scan_id"]
    assert (
        sample["5d2"]["metadata"]["data_sha256"]
        == old["5d2"]["metadata"]["data_sha256"]
    )
    assert len({m["data_sha256"] for m in lines}) == 2
    for m in lines:
        assert m["sha256"] == hashlib.sha256(ce_efg.FACTS.read_bytes()).hexdigest()
        assert m["paper_url"] == "https://doi.org/10.1016/j.jlumin.2019.05.056"
        assert m["channel"] == "absorption band position"
        assert m["kind"] == "line" and m["x_unit"] == "nm" and m["y_unit"] == "none"
        conditions = m["conditions"]
        assert conditions["hash_scope"] == "transcription"
        assert conditions["Ho_x"] == 0 and conditions["charge"] == 3
        assert conditions["split"] == "external retrospective"
        assert conditions["growth"] == "EFG"
        assert "Y2.994Ce0.006Al5O12" in conditions["sample"]
        assert "temperature_K" not in m
    with spectra.connect(path) as con:
        assert len(list(spectra.find(con))) == len(experimental_spectra.catalog()) + 5
    with pytest.raises(FileExistsError):
        ce_efg.build(path)
    assert ce_efg.read(path) == sample


def test_reject_mutated_assignments_and_wavelengths(tmp_path):
    path = tmp_path / "efg.sqlite"
    spectra.create(path, ce_efg.records())
    sample = ce_efg.read(path)
    key = sample["5d1"]["metadata"]["id"]
    with sqlite3.connect(path) as con:
        con.execute("UPDATE spectra SET scan_id='other' WHERE id=?", (key,))
    with pytest.raises(ValueError, match="sample or observable"):
        ce_efg.read(path)
    with sqlite3.connect(path) as con:
        con.execute(
            "UPDATE spectra SET scan_id=? WHERE id=?",
            (sample["5d1"]["metadata"]["scan_id"], key),
        )
        con.execute("UPDATE points SET x=458 WHERE spectrum_id=?", (key,))
    with pytest.raises(ValueError, match="numerical"):
        ce_efg.read(path)


def test_reject_unreviewed_transcription(monkeypatch, tmp_path):
    path = tmp_path / "changed.json"
    path.write_bytes(ce_efg.FACTS.read_bytes().replace(b"450", b"458"))
    monkeypatch.setattr(ce_efg, "FACTS", path)
    with pytest.raises(ValueError, match="unreviewed"):
        list(ce_efg.records())
