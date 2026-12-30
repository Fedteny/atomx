"""Exercise the L-edge importer without distributing source measurements."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scripts.experimental_sources import soft


def test_two_yields_share_one_scan(tmp_path):
    path = tmp_path / "nims_raw_data" / soft._BL11["NiO"]
    path.parent.mkdir(parents=True)
    path.write_text(
        "#Date:2021/03/30\n#File,Sample,Edge,Mode\n#1,NiO,Ni-L edge,PEY\n"
        "#Energy,Real eV,Ch0/I0,Ch1/I0,Ch2/I0\n"
        "4,3,9,12,0\n2,1,5,11,0\n"
    )
    path.with_name("metadata.json").write_text(
        json.dumps(
            dict(
                data_info=dict(facility="Ritsumeikan-SR", id="example"),
                measurement=dict(
                    absorption_edge="Ni L-edge",
                    incident_angle=60,
                    energy_calibration=[dict(energy=854)],
                ),
            )
        )
    )
    (a, x, y), (b, u, v) = soft._nims(path, tmp_path, "NiO")
    assert a["scan_id"] == b["scan_id"]
    assert a["url"] == b["url"] == "https://doi.org/10.48505/nims.3341"
    assert a["license"] == b["license"] == "CC-BY-4.0"
    assert a["sha256"] == b["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (a["channel"], b["channel"]) == ("PEY", "TEY")
    np.testing.assert_array_equal([x, y, u, v], [[1, 3], [11, 12], [1, 3], [5, 9]])
    with pytest.raises(ValueError, match="material"):
        list(soft._nims(path, tmp_path, "CoO"))


def test_rebin_energy_and_signal():
    x, y = soft._cu_bins(b"Energy (eV),Intensity\n2.01,-1\n2.03,3\n2.24,5\n")
    np.testing.assert_allclose(x, [2.02, 2.24])
    np.testing.assert_allclose(y, [1, 5])


def test_edges_require_complete_hash_matched_observations(tmp_path, monkeypatch):
    monkeypatch.setattr(soft, "_inputs", lambda root: iter(()))
    with pytest.raises(ValueError, match="Missing"):
        list(soft.iter_records(tmp_path))
    meta = dict(material="NiO", atlas_label="Kyushu 6d8d2c63")
    monkeypatch.setattr(soft, "_inputs", lambda root: iter([(meta, [1, 2], [2, 3])]))
    with pytest.raises(ValueError, match="changed"):
        list(soft.iter_records(tmp_path))


@pytest.mark.skipif(
    not os.environ.get("ATOMX_XAS_ROOT"),
    reason="Requires local MDR and Zenodo archives",
)
def test_replay_all_measured_edges():
    records = list(soft.iter_records(Path(os.environ["ATOMX_XAS_ROOT"])))
    assert len(records) == len({m["id"] for m, _, _ in records}) == 22
    assert len({m["scan_id"] for m, _, _ in records}) == 18
    assert sum(len(x) for _, x, _ in records) == 9236
    assert Counter(m["kind"] for m, _, _ in records) == {"curve": 14, "proxy": 8}
    assert all(m["access"] == "local" for m, _, _ in records)
    assert all(
        m["conditions"]["calibrated"] is False
        for m, _, _ in records
        if m["atlas_label"].startswith("Kyushu")
    )
