"""Recompute the XASLIB 92 transfer check without needing an external checkout."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import cu_k_transfer_validation as v


def test_scan_metadata_signed_transmission_and_header(tmp_path):
    raw = v.checked(v.XDI, v.XDI_SHA)
    energy, y, header, error = v.transmission(raw)
    assert len(y) == 408 and error <= 1e-9
    assert y[0] < 0 and y[-1] > 0
    assert energy[np.argmax(np.gradient(y, energy))] == v.EDGES["derivative"]
    assert header == v.EDGES["scan_header"]
    fake = tmp_path / "changed.xdi"
    fake.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="changed input"):
        v.checked(fake, v.XDI_SHA)
    for old, new, message in (
        (b"13-ID-C", b"13-ID-E", "metadata"),
        (b"Column.2: i0", b"Column.2: itrans", "metadata"),
        (b"Room Temperature", b"10 K", "metadata"),
        (b"8779.0", b"8789.0", "ascending"),
        (b"149013.7", b"-149013.7", "positive"),
        (b"-1.3070486", b"1.3070486", "log-ratio"),
    ):
        with pytest.raises(ValueError, match=message):
            v.transmission(raw.replace(old, new, 1))


def test_independent_spline_and_all_twelve_scores():
    record = json.loads((v.HERE / "report.json").read_text())
    for path in (v.HERE / "protocol.md", Path(v.__file__)):
        assert record["sources"][path.name] == v.foil.sha256(path)
    energy, y, _, _ = v.transmission(v.checked(v.XDI, v.XDI_SHA))
    models = v.predictions()
    assert set(models) == {"atomx", "previous", "feff"}
    for reference, e0 in v.EDGES.items():
        entry = record["results"][reference]
        assert entry["spline_verified"] and entry["e0_eV"] == e0
        assert max(entry["independent"].values()) < 1e-9
        target, step = v.independent(energy, y, e0)
        assert step == pytest.approx(entry["edge_step"], abs=1e-9)
        live = v.compare(models, target)
        assert entry["gates"] == live["gates"]
        for name, chi in models.items():
            scores = entry["scores"][name]
            assert live["scores"][name] == pytest.approx(scores, abs=1e-9)
            for prefix, start in (("", 0), ("high_", 40)):
                x = (chi * v.foil.GRID**2)[start:]
                z = target[start:]
                r = np.dot(x - x.mean(), z - z.mean()) / (len(z) * x.std() * z.std())
                assert scores[prefix + "pearson_r"] == pytest.approx(r, abs=1e-9)
                assert scores[prefix + "R"] == pytest.approx(
                    (x - z) @ (x - z) / (z @ z), abs=1e-9
                )
                assert scores[prefix + "amplitude"] == pytest.approx(
                    np.sqrt((x @ x) / (z @ z)), abs=1e-9
                )
        assert live["gates"]["feff"]["high"] == {"both": True, "amplitude": False}
        for model in ("previous", "feff"):
            assert all(gate["both"] for gate in live["gates"][model].values())
            assert record["robust"][model]
    with pytest.raises(ValueError, match="reference energy"):
        v.independent(energy, y, 8980.25)


def test_identical_or_rescaled_shapes_do_not_win():
    k = v.foil.GRID
    target = np.cos(k)
    raw = target / k**2
    models = {"atomx": 2 * raw, "previous": 2 * raw, "feff": raw}
    entry = v.compare(models, target)
    assert entry["scores"]["atomx"]["R"] == pytest.approx(1.0)
    for other in entry["gates"].values():
        assert not any(gate["both"] for gate in other.values())
    with pytest.raises(ValueError, match="constant high-k measurement"):
        v.compare(models, np.ones_like(target))
    with pytest.raises(ValueError, match="constant high-k prediction"):
        v.compare({**models, "feff": np.zeros_like(target)}, target)


def test_pinned_external_reducer_if_present(tmp_path):
    reducer = v.aps.HYPER_XAS / v.aps.REDUCER
    bad = tmp_path / v.aps.REDUCER
    bad.parent.mkdir()
    bad.write_text('raise AssertionError("unpinned code executed")')
    with pytest.raises(ValueError, match="changed input"):
        v.run(tmp_path)
    if reducer.is_file():
        record = json.loads((v.HERE / "report.json").read_text())
        live = v.run()
        assert live["robust"] == record["robust"]
        for edge, case in live["results"].items():
            for key, values in case["scores"].items():
                assert values == pytest.approx(
                    record["results"][edge]["scores"][key], abs=1e-9
                )
