"""Lightweight checks of the electronic input and unsigned/weighted output mistakes."""

import json
import sys

import numpy as np
import pytest

from scripts import tier2_cu_predict as predict


def test_three_site_mapping_against_frozen_archive(monkeypatch):
    archive = predict.COMPACT
    (xyz, p, delta, decay), (_, phase, _) = predict.inputs(archive)
    assert xyz.shape == (177, 3)
    assert p.shape == decay.shape == (61,)
    np.testing.assert_array_equal(delta[:, [0, 1, -1]], phase)
    original = predict.shells.electronic_inputs

    def swapped(*args):
        xyz, k, d, loss = original(*args)
        d[:, [1, -1]] = d[:, [-1, 1]]
        return xyz, k, d, loss

    monkeypatch.setattr(predict.shells, "electronic_inputs", swapped)
    with pytest.raises(AssertionError):
        predict.inputs(archive)


def test_compact_contents_and_digest(tmp_path):
    payload = predict.COMPACT.read_bytes()
    doc = json.loads(payload)
    assert set(doc) == {
        "model",
        "source_sha256",
        "units",
        "k",
        "p",
        "core",
        "electronic",
        "p_16_0",
        "p_16_2",
        "p_1_0",
    }
    for key in predict.SITE_TABLES:
        assert np.shape(doc[key]) == (61, 13)
    for key in predict.VECTORS:
        assert np.shape(doc[key]) == (61,)
    altered = tmp_path / "changed.json"
    altered.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="digest"):
        predict.inputs(altered)


@pytest.mark.skipif(
    not predict.bend.ARCHIVE.exists(), reason="optional original NPZ absent"
)
def test_compact_roundtrip_matches_original_bitwise():
    archive = predict.bend.ARCHIVE
    assert predict.export_json(archive) == predict.COMPACT.read_bytes()
    with np.load(archive, allow_pickle=False) as original:
        for key, value in predict._compact_tables(predict.COMPACT).items():
            source = original[key]
            if source.ndim == 2:
                source = source[:, :13]
            assert value.tobytes() == source.tobytes()
    compact, original = predict.inputs(predict.COMPACT), predict.inputs(archive)
    for group, ref in zip(compact, original, strict=True):
        for new, old in zip(group, ref, strict=True):
            assert new.shape == old.shape and new.tobytes() == old.tobytes()


@pytest.mark.parametrize("temps", [[], [-1.0], [np.nan], [np.inf], 20, [1j]])
def test_bad_temperature_fails_before_calculation(temps, tmp_path):
    with pytest.raises(ValueError, match="temperature"):
        predict.run(tmp_path / "absent", tmp_path / "out.npz", temperatures=temps)


def test_archive_guard_and_output(tmp_path):
    altered = tmp_path / "changed.npz"
    altered.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        predict.run(altered, tmp_path / "out.npz")
    with pytest.raises(ValueError, match="distinct"):
        predict.run(altered, altered)
    assert altered.read_bytes() == b"changed"


@pytest.mark.parametrize("bending", [False, True])
@pytest.mark.parametrize("engine", ["direct", "reciprocal"])
def test_forward_cli_one_shared_path_pass_and_signed_sum(
    tmp_path, monkeypatch, bending, engine
):
    # Keep the actual archive, geometry, shell assembly, CLI and file format.
    # Replace only the three heavy contractions with tagged signed results.
    calls = []
    x = np.linspace(-0.01, 0.01, 61)
    temps = [293, 11]

    def paths(xyz, p, d, decay, *, temperatures_K, half_length_A, max_legs):
        calls.append("paths")
        np.testing.assert_array_equal(temperatures_K, temps)
        assert half_length_A == 8 and max_legs == 6
        assert d.shape == (61, 177, 13)
        out = []
        for t in temperatures_K:
            leg = np.zeros((5, 61))
            leg[0] = x
            exact = leg.copy()
            exact[-1] = x * (t / 293)
            out.append(
                dict(count=predict.COUNT, classes=predict.CLASSES, exact=exact, leg=leg)
            )
        return out

    def propagate(inputs, t):
        calls.append(("full", t))
        return predict.real_space.KEdgeModulation(
            inputs[1], x, -2 * x, np.full(61, 1e-13), 1929
        )

    def series(xyz, k, d, *, leg_factors, refine=False):
        calls.append("series")
        assert refine is False  # the original CLI retains complex128 factorization
        assert len(leg_factors) == len(temps)
        return [
            predict.real_space.KEdgeModulation(k, x, -2 * x, np.full(61, 1e-13), 1929)
            for t in temps
        ]

    def correction(t, p, phase, decay):
        calls.append(("bend", t))
        assert phase.shape == (61, 3, 13)
        return -x * (t / 1000)

    monkeypatch.setattr(predict.closed_paths, "closed_paths_temperatures", paths)
    monkeypatch.setattr(predict.shells, "propagate", propagate)
    monkeypatch.setattr(predict.reciprocal, "cubic_k_edge_series", series)
    monkeypatch.setattr(predict.bend, "correction", correction)
    # Missing experiment and FEFF references must not affect prediction.
    monkeypatch.setattr(predict.foil, "ARCHIVE", tmp_path / "missing.zip")
    monkeypatch.setattr(predict.bend, "BASE", tmp_path / "missing.csv")
    monkeypatch.setattr(predict.bend, "ARCHIVE", tmp_path / "missing.npz")
    output = tmp_path / "prediction.npz"
    argv = [
        "predict",
        str(predict.COMPACT),
        str(output),
        "--temperatures",
        "293",
        "11",
    ]
    if engine == "direct":
        argv.extend(["--engine", "direct"])
    if bending:
        argv.append("--bending")
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    expected = ["paths"] + (
        ["series"] if engine == "reciprocal" else [("full", t) for t in temps]
    )
    if bending:
        expected.extend(("bend", t) for t in temps)
    assert calls == expected
    with np.load(output, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["k"], np.arange(30, 91) / 10)
        np.testing.assert_array_equal(f["temperatures_K"], temps)
        np.testing.assert_array_equal(f["count"], [176, 5310, 41910, 108960, 42240])
        reference = np.array([-2 * x + x * (t / 293) for t in temps])
        delta = (
            np.array([-x * (t / 1000) for t in temps])
            if bending
            else np.zeros_like(reference)
        )
        np.testing.assert_array_equal(f["chi"], reference)
        np.testing.assert_array_equal(f["delta_chi"], delta)
        np.testing.assert_array_equal(f["combined"], reference + delta)
        meta = json.loads(f["metadata"].item())
        assert meta["engine"] == engine
        assert ("reciprocal.py" in meta["source_sha256"]) == (engine == "reciprocal")
        assert meta["max_residual"] == 1e-13 and meta["bending"] is bending
        assert meta["archive_sha256"] == predict.JSON_SHA256
        assert meta["original_npz_sha256"] == predict.bend.EXPECTED["results.npz"]
        assert "closed_paths.py" in meta["source_sha256"]
