"""Source identities, axes and experimental columns for the measurement database."""

import hashlib
import json

import numpy as np
import pytest

from scripts.experimental_sources import other
from scripts.tier2_xps_core65 import REFERENCES


def test_core65_experimental_sites_are_not_predicted_sticks():
    rows = list(other.iter_xps())
    assert len(rows) == len({meta["id"] for meta, _, _ in rows}) == 14
    assert {(m["material"], m["element"]): x.item() for m, x, _ in rows} == {
        (name, atom): energy
        for name, sites in REFERENCES.items()
        for atom, energy in sites.items()
    }
    for meta, x, y in rows:
        assert meta["kind"] == "line" and x.shape == (1,) and y is None
        assert meta["locator"].endswith(f"/holes/{meta['element']}/experiment_eV")
        assert meta["conditions"]["table_S1_refs"]
        assert meta["url"].endswith("9b03423.s001")


def test_eels_preserves_signed_channels_and_pairing(tmp_path, monkeypatch):
    monkeypatch.setattr(other, "_TIER", tmp_path)
    folder = tmp_path / "eels"
    folder.mkdir()
    raw = b"#SPECTRUM\n-1.009,4\n0.0001,-3\n1.009,7\n"
    hashes = {}
    for name in ("21634", "21635", "21611", "21614"):
        hashes[name] = hashlib.sha256(raw).hexdigest()
        (folder / f"{name}.txt").write_bytes(raw)
    (folder / "21635.txt").rename(folder / "Dspec16f4H0.msa")
    (folder / "metrics.json").write_text(json.dumps({"experiment_sha256": hashes}))
    rows = list(other.iter_eels(folder))
    pairs = {m["id"]: m["conditions"]["associated_record"] for m, _, _ in rows}
    assert len(pairs) == 4
    for meta, x, y in rows:
        assert meta["access"] == "local"
        assert pairs[pairs[meta["id"]]] == meta["id"]
        np.testing.assert_array_equal(x, [-1.009, 0.0001, 1.009])
        np.testing.assert_array_equal(y, [4, -3, 7])
    (folder / "21611.txt").write_bytes(raw + b"2,5\n")
    with pytest.raises(ValueError, match="SHA-256"):
        list(other.iter_eels(folder))


def test_ce_transmission_and_repeated_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(other, "_TIER", tmp_path)
    (tmp_path / "xas").mkdir()
    (tmp_path / "nims_raw_data").mkdir()
    scans = {}
    for label, raw in {
        "L3": b"5723 0.2\n5724 -0.4\n",
        "L2": b"".join(f"{i + 6000} {i}\n".encode() for i in range(460))
        + b"6460 460\n" * 238,
        "APS": b"5723 7 4\n5724 3 4\n",
    }.items():
        directory = tmp_path if label == "APS" else tmp_path / "nims_raw_data"
        (directory / label).write_bytes(raw)
        scans[label] = dict(file=label, sha256=hashlib.sha256(raw).hexdigest())
    (tmp_path / "xas/metrics.json").write_text(json.dumps({"scans": scans}))
    l3, l2, aps = other.iter_ce(tmp_path)
    assert l2[0]["license"] == l3[0]["license"] == "CC-BY-4.0"
    np.testing.assert_array_equal(l3[1], [5723, 5724])
    np.testing.assert_array_equal(l3[2], [0.2, -0.4])
    np.testing.assert_array_equal(l2[1], np.arange(6000, 6461))
    assert l2[2][-1] == 460
    np.testing.assert_allclose(aps[2], np.log([7 / 4, 3 / 4]))
