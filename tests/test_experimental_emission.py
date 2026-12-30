"""Keep published raw RIXS intensities separate from fitted channels."""

import hashlib

import numpy as np
import pytest

from scripts.experimental_sources import emission


def test_film_specific_columns_and_loss_order(tmp_path, monkeypatch):
    path = tmp_path / "Fig_1_B.csv"
    films = ["LCO", "LCCO", "LSCO", "LBCO"]
    rows = [",".join(f"{s}_fit,{s}_raw_RIXS_int,{s}_energy" for s in films)]
    for i in range(214):
        rows.append(",".join(f"forbidden,{i + j},{20 + j - i / 100}" for j in range(4)))
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="changed Zenodo"):
        next(emission.iter_records(tmp_path))
    monkeypatch.setattr(
        emission, "_DIGEST", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    records = list(emission.iter_records(tmp_path))
    assert len({m["scan_id"] for m, _, _ in records}) == 4
    for m, x, y in records:
        j = films.index(m["id"].split("-")[-1].upper())
        np.testing.assert_array_equal(y, np.arange(213, -1, -1) + j)
        np.testing.assert_array_equal(x, 20 + j - np.arange(213, -1, -1) / 100)
        assert m["axis"] == "energy_loss" and m["x_unit"] == "eV"
