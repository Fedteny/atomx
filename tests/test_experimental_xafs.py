"""Check K-edge imports against experimental columns on the native grids."""

import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from scripts.experimental_sources import xafs


def test_xdi_preserves_existing_absorption_and_temperature(tmp_path):
    scans = xafs.iter_records(tmp_path)
    for path, col, number in [(xafs.nsls.XDI, 1, 91), (xafs.rt.XDI, 3, 92)]:
        meta, x, y = next(scans)
        np.testing.assert_array_equal([x, y], np.loadtxt(path, usecols=(0, col)).T)
        assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert meta["url"].endswith(f"/spectrum/{number}/")
        assert meta.get("temperature_K") == (10 if number == 91 else None)
    with pytest.raises(FileNotFoundError, match="89_Cu"):
        next(scans)


def test_chromium_rejects_changed_source(tmp_path):
    folder = tmp_path / "xaslib"
    folder.mkdir()
    (folder / "43_cr2o3_100K_001.xdi").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        next(xafs.chromium_scans(tmp_path))


@pytest.mark.skipif(not os.environ.get("ATOMX_XAS_ROOT"), reason="external XDI files")
def test_chromium_replays_both_detectors():
    from scripts import experimental_spectra as cli

    root = Path(os.environ["ATOMX_XAS_ROOT"])
    released = {m["id"]: (x, y) for m, x, y in cli.records() if m["element"] == "Cr"}
    scans = list(xafs.chromium_scans(root))
    assert len(scans) == len(released) == 30
    for meta, x, y in scans:
        path = root / "xaslib" / meta["locator"].split()[0]
        energy, incident, transmitted, reference = np.loadtxt(path).T
        ratio = (
            transmitted / reference
            if meta["id"].endswith("-ref")
            else incident / transmitted
        )
        np.testing.assert_array_equal(x, energy)
        np.testing.assert_allclose(y, np.log(ratio), rtol=1e-14)
        stored_x, stored_y = released[meta["id"]]
        np.testing.assert_array_equal(stored_x, x)
        np.testing.assert_allclose(stored_y, y, rtol=1e-14, atol=0)


def test_sulfur_rejects_changed_source(tmp_path):
    folder = tmp_path / "xaslib"
    folder.mkdir()
    (folder / "154_CaS_rt_001.xdi").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        next(xafs.sulfur_scans(tmp_path))


@pytest.mark.skipif(not os.environ.get("ATOMX_XAS_ROOT"), reason="external XDI files")
def test_sulfur_matches_all_native_samples():
    from scripts import experimental_spectra as cli

    root = Path(os.environ["ATOMX_XAS_ROOT"])
    released = {m["id"]: (x, y) for m, x, y in cli.records() if m["element"] == "S"}
    scans = list(xafs.sulfur_scans(root))
    assert len(scans) == 9
    for meta, x, y in scans:
        path = root / "xaslib" / meta["locator"].split()[0]
        energy, counts, monitor = np.loadtxt(path).T
        np.testing.assert_array_equal(x, energy)
        np.testing.assert_array_equal(y, counts / monitor)
        np.testing.assert_array_equal(released[meta["id"]], [x, y])


@pytest.mark.skipif(not os.environ.get("ATOMX_XAS_ROOT"), reason="external XDI files")
def test_strontium_replays_signed_xdi_channels(monkeypatch):
    root = Path(os.environ["ATOMX_XAS_ROOT"])
    # The XDI replay does not require either Zenodo EXAFS archive.
    monkeypatch.setattr(xafs, "_cu_series", lambda archive: ())
    monkeypatch.setattr(xafs, "_nio_series", lambda archive: ())
    scans = [row for row in xafs.iter_records(root) if row[0]["element"] == "Sr"]
    assert len(scans) == 34
    assert sum(len(y) for _, _, y in scans) == 11259
    numbers = [*range(203, 213), *range(219, 225)]
    expected = {f"xaslib-{n}" for n in numbers}
    expected.update(f"xaslib-{n}-ref" for n in numbers if n >= 207)
    expected.update(f"xaslib-{n}-fluor" for n in (210, 211, 212, 222, 223, 224))
    assert {m["id"] for m, _, _ in scans} == expected
    for meta, x, y in scans:
        path = root / "xaslib" / meta["locator"].split()[0]
        number, sample, temp, _ = path.name.split("_")
        key = f"xaslib-{number}"
        assert meta["scan_id"] == key
        assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert meta["url"].endswith(f"/spectrum/{number}/")
        assert meta["x_unit"] == "eV" and meta["y_unit"] == "unknown"
        assert meta["license"] == "CC0-1.0"
        conditions = meta["conditions"]
        station = "SSRL 4-3 (?)" if sample == "SrCO3" else "SSRL 4-3"
        assert conditions["beamline"] == station
        assert conditions["monochromator"] == "Si(220)"
        assert ("detector" in conditions) == (number != "206")
        values = np.loadtxt(path).T
        suffix = meta["id"].removeprefix(key)
        channel, signal, column = {
            "": ("transmission", "mutrans", 1),
            "-ref": ("reference", "murefer", len(values) - 2),
            "-fluor": ("fluorescence", "mufluor", 2),
        }[suffix]
        assert (meta["channel"], meta["signal"]) == (channel, signal)
        np.testing.assert_array_equal(x, values[0])
        np.testing.assert_array_equal(y, values[column])
        if channel == "reference":
            assert meta["material"] == "SrCO3"
            assert "temperature_K" not in meta
            assert not {"temperature", "preparation"} & conditions.keys()
        else:
            assert meta["material"] == sample
            assert conditions["temperature"] == (
                "room temperature" if temp == "rt" else temp
            )
            assert meta.get("temperature_K") == (
                None if temp == "rt" else int(temp[:-1])
            )
            assert conditions["preparation"].startswith("powder")


def test_strontium_rejects_changed_source(tmp_path):
    folder = tmp_path / "xaslib"
    folder.mkdir()
    (folder / "203_SrCO3_12K_01.xdi").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        next(xafs.strontium_scans(tmp_path))


def test_nio_excludes_the_fit_and_keeps_the_entire_signal(tmp_path, monkeypatch):
    archive = tmp_path / "nio.zip"
    raw = "# k chi_fit chi_exp\n" + "".join(
        f"{i / 20} forbidden {-i}\n" for i in range(1, 401)
    )
    with zipfile.ZipFile(archive, "w") as z:
        for t in xafs.nio.TEMPERATURES:
            z.writestr(f"NiO_green_{t}K_Ni_K_EXAFS_aver_EXAFS_best_fit.dat", raw)
    monkeypatch.setattr(
        xafs.nio, "DIGEST", hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    records = list(xafs._nio_series(archive))
    assert len(records) == 11
    for meta, k, y in records:
        assert meta["y_unit"] == "unknown"
        np.testing.assert_array_equal(k, np.arange(1, 401) / 20)
        np.testing.assert_array_equal(y, -np.arange(1, 401))
    with archive.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        next(xafs._nio_series(archive))


def test_cu_native_grid_already_weighted_and_pinned(tmp_path, monkeypatch):
    archive = tmp_path / "cu.zip"
    raw = b"# E0 = 8981.0\n# Energy shift = 0\n# k power = 2.0\n1 -1\n5 2\n12 3\n"
    with zipfile.ZipFile(archive, "w") as z:
        for member in xafs.cu.MEMBERS:
            z.writestr(member, raw)
    with pytest.raises(ValueError, match="changed Cu foil"):
        next(xafs._cu_series(archive))
    monkeypatch.setattr(xafs.cu, "DIGESTS", (hashlib.sha256(raw).hexdigest(),) * 10)
    expected = xafs.cu.targets(archive)
    for (meta, k, y), row in zip(xafs._cu_series(archive), expected, strict=True):
        assert meta["conditions"]["k_power"] == 2
        assert meta["y_unit"] == "Å⁻²"
        np.testing.assert_array_equal(k, [1, 5, 12])
        np.testing.assert_array_equal(y, [-1, 2, 3])
        np.testing.assert_array_equal(xafs.foil.on_grid(k, y), row)
