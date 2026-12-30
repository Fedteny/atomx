"""End-to-end controls for provenance and paired numerical data."""

import hashlib
import json
import sqlite3
from collections import Counter

import numpy as np
import pytest

from atomx.reference_data import spectra
from scripts import experimental_spectra as cli
from scripts.experimental_sources import freeze


@pytest.fixture(scope="module")
def public(tmp_path_factory):
    path = tmp_path_factory.mktemp("public") / "spectra.sqlite"
    spectra.create(path, cli.records())
    return path


def test_public_release(public):
    with spectra.connect(public) as con:
        spectra.verify(con, catalog=cli.catalog())
        entries = list(spectra.find(con))
        assert (len(entries), sum(r["available"] for r in entries)) == (202, 176)
        assert sum(r["n"] for r in entries) == 108215
        assert con.execute("select count(*) from points").fetchone()[0] == 94887
        assert Counter(r["kind"] for r in entries) == dict(line=14, curve=180, proxy=8)
        assert len({r["data_sha256"] for r in entries}) == 202
        assert len({r["scan_id"] for r in entries}) == 198
        assert all(r["available"] == (r["access"] == "bundled") for r in entries)
        assert all(
            r["license"] in ("CC-BY-4.0", "CC0-1.0")
            for r in entries
            if r["available"] and r["kind"] != "line"
        )
        assert all(
            r["url"].startswith("https://") and r["citation"] and r["locator"]
            for r in entries
        )
        with pytest.raises(FileNotFoundError, match="eelsdb.eu"):
            spectra.read(con, "eelsdb-21635")
        with pytest.raises(KeyError):
            spectra.read(con, "missing")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            con.execute("delete from spectra")
        with pytest.raises(ValueError, match="unknown filter"):
            list(spectra.find(con, **{"id or 1": 123}))


def test_scans_match_atlas_and_channels(public):
    archive = json.loads((cli.ROOT / "docs/spectra_atlas/matched.json").read_bytes())
    registered = {
        (e["material"], e["scan"]): e["observation"] for e in archive["edges"]
    }
    with spectra.connect(public) as con:
        soft = list(spectra.find(con, technique="XAS", edge="L2,3"))
        assert {
            (e["material"], e["atlas_label"]): e["data_sha256"] for e in soft
        } == registered
        assert len(soft) == 22 and len({r["scan_id"] for r in soft}) == 18
        for row in soft:
            if row["atlas_label"].startswith("BL-11"):
                group = list(spectra.find(con, scan_id=row["scan_id"]))
                assert {r["channel"] for r in group} == {"TEY", "PEY"}
                assert len({r["sha256"] for r in group}) == 1
                assert len({r["data_sha256"] for r in group}) == 2


def test_real_curves_and_discrete_lines(public):
    with spectra.connect(public) as con:
        meta, x, y = spectra.read(con, "core65-carbon-monoxide-o-1s")
        assert y is None and meta["x_unit"] == "eV" and x.size == 1
        assert len(list(spectra.find(con, technique="RIXS"))) == 4
        assert len(list(spectra.find(con, technique="XANES", element="P"))) == 22
        assert len(list(spectra.find(con, technique="XPS", kind="curve"))) == 109
        for m in spectra.find(con, material="Li-doped MoS2"):
            assert m["conditions"]["photon_energy_eV"] > 0 and m["paper_url"].endswith(
                "3c00669"
            )
        meta, k, y = spectra.read(con, "zenodo-19785544-300k")
        assert meta["signal"] == "chi_exp" and meta["y_unit"] == "unknown"
        # The published coordinates retain more digits than the nominal grid.
        assert (
            hashlib.sha256(k.astype("<f8").tobytes()).hexdigest()
            == "40c675e9bf8665bbd4c4a26c70fc0dd048ef28edc8635b9d4dde60be25974185"
        )
        np.testing.assert_array_equal(np.round(k, 10), np.arange(1, 401) / 20)
        assert (y < 0).any() and (y > 0).any()
        m, k, y = spectra.read(con, "zenodo-15127434-293k")
        assert m["conditions"]["k_power"] == 2 and len(k) == 906
        assert not list(spectra.find(con, material="Cu' OR 1=1"))


def _sample(**changes):
    row = next(t for t in cli.catalog() if t["id"] == "xaslib-91").copy()
    for field in ["n", "x_min", "x_max", "data_sha256", "sha256", "temperature_K"]:
        row.pop(field)
    row.update(
        id="fixture",
        scan_id="fixture",
        access="local",
        locator="synthetic.csv",
        source="Synthetic test only",
        sha256="a" * 64,
    )
    row.update(changes)
    return row


@pytest.mark.parametrize(
    "meta,x,y",
    [
        (dict(citation=""), [1, 2], [0, 1]),
        (dict(url="javascript:alert(1)"), [1, 2], [0, 1]),
        (dict(x_unit="Å⁻¹"), [1, 2], [0, 1]),
        (dict(temperature_K=-1), [1, 2], [0, 1]),
        (dict(kind="line", y_unit="none"), [1], [1]),
        (dict(kind="line", y_unit="none"), [1, 2], None),
        ({}, [1, 1], [0, 1]),
        ({}, [1, 2], [0, np.nan]),
        ({}, [1, 2], [0, 1j]),
        (dict(data_sha256="a" * 64), [1, 2], [0, 1]),
    ],
)
def test_invalid_measurements_rejected(meta, x, y):
    with pytest.raises(ValueError):
        spectra.describe(_sample(**meta), x, y)


def test_atomic_ingestion_and_corruption(tmp_path):
    path = tmp_path / "new.sqlite"
    row = (_sample(), [1, 2], [0, -3])
    with pytest.raises(sqlite3.IntegrityError):
        spectra.create(path, [row, row])
    assert not path.exists()
    spectra.create(path, [row])
    with pytest.raises(FileExistsError):
        spectra.create(path, [])
    with spectra.connect(path, writable=True) as con:
        con.execute("update points set y=42 where i=1")
        with pytest.raises(ValueError, match="changed numerical"):
            spectra.verify(con)


def test_source_mismatch(tmp_path):
    path = tmp_path / "new.sqlite"
    row = (_sample(), [1, 2], [0, -3])
    info, _ = spectra.describe(*row)
    spectra.create(path, [row])
    with spectra.connect(path, writable=True) as con:
        con.execute("update spectra set material='other'")
        with pytest.raises(ValueError, match="catalog mismatch"):
            spectra.verify(con, catalog=[info])


def test_cli_add_and_export(tmp_path, public, capsys):
    path = tmp_path / "private.sqlite"
    path.write_bytes(public.read_bytes())
    spec = tmp_path / "meta.json"
    data = tmp_path / "obs.csv"
    data.write_text("x,y\n1,-0.0\n2,-2.5\n")
    info = _sample(citation="</script><script>unsafe()</script>")
    spec.write_text(json.dumps(info))
    args = ["--db", str(path)]
    with pytest.raises(ValueError, match="source hash"):
        cli.main([*args, "add", str(spec), str(data)])
    info.pop("sha256")
    spec.write_text(json.dumps(info))
    cli.main([*args, "add", str(spec), str(data)])
    with pytest.raises(sqlite3.IntegrityError):
        cli.main([*args, "add", str(spec), str(data)])
    capsys.readouterr()
    cli.main([*args, "export", "fixture"])
    assert capsys.readouterr().out == "x,y\n1.0,0.0\n2.0,-2.5\n"
    cli.main([*args, "list", "--id", "fixture"])
    assert (
        json.loads(capsys.readouterr().out)["sha256"]
        == hashlib.sha256(data.read_bytes()).hexdigest()
    )
    html = tmp_path / "page.html"
    cli.main([*args, "browse", str(html)])
    page = html.read_text()
    assert "<script>unsafe()" not in page and "@@SPECTRA@@" not in page
    rows = json.loads(page.split('id="data">')[1].split("</script>")[0])
    eels = next(r for r in rows if r["id"] == "eelsdb-21635")
    assert "x" not in eels and "y" not in eels


def test_no_unreviewed_series_in_release(tmp_path):
    out = tmp_path / "collection"
    meta = _sample(license="unverified", access="bundled")
    with pytest.raises(ValueError, match="redistribution"):
        freeze.freeze([(meta, [1, 2], [1, 2])], out)
    freeze.freeze([(_sample(), [1, 2], [1, 2])], out)
    assert list(cli.records(folder=out))[0][1:] == (None, None)
    np.savez(out / "points.npz", fixture=np.ones((2, 2)))
    with pytest.raises(ValueError, match="access labels"):
        list(cli.records(folder=out))
