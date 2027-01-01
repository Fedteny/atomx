"""End-to-end controls for provenance and paired numerical data."""

import hashlib
import json
import sqlite3
from collections import Counter

import numpy as np
import pytest

from atomx.reference_data import spectra
from scripts import experimental_spectra as cli
from scripts.experimental_sources import atomic, ce_n2, freeze, non_xas


@pytest.fixture(scope="module")
def public(tmp_path_factory):
    path = tmp_path_factory.mktemp("public") / "spectra.sqlite"
    spectra.create(path, cli.records())
    return path


def test_public_release(public):
    with spectra.connect(public) as con:
        spectra.verify(con, catalog=cli.catalog())
        entries = list(spectra.find(con))
        assert (len(entries), sum(r["available"] for r in entries)) == (353, 327)
        assert sum(r["n"] for r in entries) == 135044
        assert con.execute("select count(*) from points").fetchone()[0] == 121716
        assert Counter(r["kind"] for r in entries) == dict(line=84, curve=261, proxy=8)
        assert len({r["data_sha256"] for r in entries}) == 353
        assert len({r["scan_id"] for r in entries}) == 313
        assert len({r["url"] for r in entries}) == 86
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


def test_strontium_native_channels(public):
    with spectra.connect(public) as con:
        rows = list(spectra.find(con, technique="XAS", element="Sr", edge="K"))
        assert Counter(r["signal"] for r in rows) == {
            "mutrans": 16,
            "murefer": 12,
            "mufluor": 6,
        }
        assert Counter(Counter(r["scan_id"] for r in rows).values()) == {
            1: 4,
            2: 6,
            3: 6,
        }
        for row in rows:
            sample, energy, _ = spectra.read(con, row["scan_id"])
            _, x, _ = spectra.read(con, row["id"])
            np.testing.assert_array_equal(x, energy)
            assert sample["signal"] == "mutrans"
            assert row["sha256"] == sample["sha256"]
            assert row["license"] == "CC0-1.0"
            if row["signal"] == "murefer":
                assert row["material"] == "SrCO3"
                assert "temperature_K" not in row
                assert "preparation" not in row["conditions"]
            else:
                assert row["material"] == sample["material"]
                assert row.get("temperature_K") == sample.get("temperature_K")

        # The third column is the reference at 10 K but fluorescence at room T.
        cold, _, ref = spectra.read(con, "xaslib-207-ref")
        assert ref[0] == -1.1264039
        assert spectra.read(con, cold["scan_id"])[0]["temperature_K"] == 10
        assert spectra.read(con, "xaslib-222")[2][0] == -1.6204046
        assert spectra.read(con, "xaslib-222-fluor")[2][0] == 0.3640663
        assert spectra.read(con, "xaslib-222-ref")[2][0] == 1.0371163
        assert spectra.read(con, "xaslib-203")[0]["temperature_K"] == 12
        with pytest.raises(KeyError):
            spectra.read(con, "xaslib-203-ref")


def test_chromium_sample_and_reference_share_scans(public):
    with spectra.connect(public) as con:
        rows = list(spectra.find(con, technique="XAS", element="Cr", edge="K"))
        assert len(rows) == 30
        assert set(Counter(r["scan_id"] for r in rows).values()) == {2}
        sample = [r for r in rows if r["signal"] == "mutrans"]
        assert Counter(r["material"] for r in sample) == {
            "Cr2O3": 7,
            "K2CrO4": 6,
            "Na2CrO4": 2,
        }
        assert Counter(r.get("temperature_K") for r in sample) == {
            100: 3,
            15: 6,
            None: 6,
        }
        for row in sample:
            key = row["scan_id"]
            meta, x, y = spectra.read(con, key)
            foil, xr, yr = spectra.read(con, key + "-ref")
            assert foil["scan_id"] == key
            assert meta["sha256"] == foil["sha256"]
            assert foil["material"] == "Cr" and foil["signal"] == "murefer"
            assert "temperature_K" not in foil
            assert "preparation" not in foil["conditions"]
            np.testing.assert_array_equal(xr, x)
            assert len(x) == 396
            if key == "xaslib-43":
                assert x[0] == 5759.989
                assert y[0] == pytest.approx(np.log(210048.8 / 10935.702384))
                assert yr[0] == pytest.approx(np.log(10935.702384 / 1395.300612))


def test_sulfur_fluorescence_preserves_acquisitions(public):
    with spectra.connect(public) as con:
        rows = list(spectra.find(con, technique="XAS", element="S", edge="K"))
        assert Counter(r["material"] for r in rows) == {"CaS": 4, "MgS": 4, "NiSO4": 1}
        assert len({r["scan_id"] for r in rows}) == 9
        assert len({r["conditions"]["start_time"] for r in rows}) == 9
        for row in rows:
            assert row["channel"] == "fluorescence"
            assert row["signal"] == "ifluor/i0"
            assert row["license"] == "CC0-1.0"
        _, x, y = spectra.read(con, "xaslib-154")
        assert (len(x), x[0], x[-1]) == (299, 2446.998, 2543.999)
        assert y[0] == 784.10 / 9648067.00
        _, x, y = spectra.read(con, "xaslib-167")
        assert (len(x), x[0], x[-1]) == (272, 2450.0, 2672.002)
        assert y[-1] == 12142.4554 / 19409.00


def test_original_release_keeps_metadata_and_numerical_digests():
    added = {
        m["id"]
        for factory in (non_xas.iter_xps, non_xas.iter_xes, non_xas.iter_optics)
        for m, _, _ in factory()
    }
    sulfur = {f"xaslib-{n}" for n in (154, 155, 156, 157, 162, 163, 164, 165, 167)}
    chromium = {f"xaslib-{n}" for n in (*range(43, 50), *range(72, 78), 81, 82)}
    strontium = {f"xaslib-{n}" for n in (*range(203, 213), *range(219, 225))}
    heavy_lines = {
        f"nist-{n}-{line}"
        for n in ("sr", "pd", "cd", "xe", "ba", "yb", "hg")
        for line in ("kl2", "kl3")
    }
    ce_and_n2 = {m["id"] for m, _, _ in ce_n2.iter_records()}
    original = [r for r in cli.catalog() if r["id"] not in ce_and_n2]
    previous = json.dumps(
        dict(version=1, records=original), indent=2, ensure_ascii=False, sort_keys=True
    )
    assert hashlib.sha256((previous + "\n").encode()).hexdigest() == (
        "d10af6dd1715795fc9790bf807c8c4681b7ddc340a600821f29c4c3ed00fcb27"
    )
    new = {m["id"] for m, _, _ in atomic.iter_records()}
    before_asd = [r for r in original if r["id"] not in new]
    previous = json.dumps(
        dict(version=1, records=before_asd),
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    )
    assert (
        hashlib.sha256((previous + "\n").encode()).hexdigest()
        == "e77414f6298e727961f36f3c1290c18d8cef5a2fc90b3fcc6174925847173ae5"
    )
    before_heavy = [r for r in before_asd if r["id"] not in heavy_lines]
    assert len(before_heavy) == 304
    previous = json.dumps(
        dict(version=1, records=before_heavy),
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    )
    assert (
        hashlib.sha256((previous + "\n").encode()).hexdigest()
        == "a985f69e20523103e5d3cd929ee2d133da59b31be008c3a69bd7113dc8258ac5"
    )
    before_sr = [r for r in before_heavy if r["scan_id"] not in strontium]
    assert len(before_sr) == 270
    prior_release = json.dumps(
        dict(version=1, records=before_sr), indent=2, ensure_ascii=False, sort_keys=True
    )
    assert hashlib.sha256((prior_release + "\n").encode()).hexdigest() == (
        "c5ddbe14f82c3b8d445803e3c16e0d6e02bbbfa77a3ec9653d06213cb2944f81"
    )
    before_cr = [r for r in before_sr if r["scan_id"] not in chromium]
    assert len(before_cr) == 240
    baseline = json.dumps(
        dict(version=1, records=before_cr), indent=2, ensure_ascii=False, sort_keys=True
    )
    assert hashlib.sha256((baseline + "\n").encode()).hexdigest() == (
        "eb7c111ab741cfde6d380bc9be355c67072e2af241d15a23fc84093620a6c7de"
    )
    previous = [r for r in before_cr if r["id"] not in sulfur]
    assert len(previous) == 231
    v1 = json.dumps(
        dict(version=1, records=previous), indent=2, ensure_ascii=False, sort_keys=True
    )
    assert hashlib.sha256((v1 + "\n").encode()).hexdigest() == (
        "2fa9916320e5664bc9f39d2ee8fd4f465a38220da4695050926f1becb553b7c5"
    )
    prior = [r for r in previous if r["id"] not in added]
    assert len(prior) == 202
    content = json.dumps(
        dict(version=1, records=prior), indent=2, ensure_ascii=False, sort_keys=True
    )
    assert hashlib.sha256((content + "\n").encode()).hexdigest() == (
        "86e254228c8b1fb55a2e69ab8484da352da62b11e283fc171f1a2968ed2161b0"
    )


def test_core65_inequivalent_sites(public):
    archive = json.loads((cli.ROOT / "docs/non_xas/xps.json").read_bytes())
    with spectra.connect(public) as con:
        rows = list(spectra.find(con, technique="XPS", kind="line"))
        assert len(rows) == 30 and len({r["material"] for r in rows}) == 18
        found = set()
        for row in rows:
            if row["material"] not in archive["molecules"]:
                continue
            m, x, y = spectra.read(con, row["id"])
            site = m["conditions"]["site"]
            found.add((m["material"], site))
            source = archive["molecules"][m["material"]]["lines"][site]
            assert x.tolist() == [source["experiment_eV"]] and y is None
            assert m["conditions"]["table_S1_refs"] == source["reference"]
            assert (
                m["sha256"]
                == m["conditions"]["table_sha256"]
                == archive["table_sha256"]
            )
        assert len(found) == 16


def test_xes_keeps_direct_values_uncertainties_and_ne_blend(public):
    source = json.loads((cli.ROOT / "docs/non_xas/nist.json").read_bytes())
    source.update(json.loads((cli.ROOT / "docs/nist_next/nist.json").read_bytes()))
    source.update(
        json.loads((cli.ROOT / "docs/nist_poles/independent.json").read_bytes())["refs"]
    )
    with spectra.connect(public) as con:
        lines = list(spectra.find(con, technique="XES"))
        assert {m["element"] for m in lines} == set(source)
        assert Counter(row["edge"] for row in lines) == {
            "KL2": 12,
            "KL3": 12,
            "KL2,3": 1,
        }
        for row in lines:
            m, x, y = spectra.read(con, row["id"])
            assert m["axis"] == "emission_energy" and y is None
            data = source[m["element"]]
            assert m["url"] == data["url"]
            c = m["conditions"]
            assert m["sha256"] == c["table_sha256"] == data["sha256"]
            assert (m["edge"] == "KL2,3") == (m["element"] == "Ne")
            for key in ("KL2", "KL3") if c["blend"] else [m["edge"]]:
                line = data["lines"][key]
                assert x.tolist() == [line["direct_eV"]]
                assert all(c[k] == line[k] for k in ("direct_unc_eV", "ref", "blend"))


def test_optical_channels_share_the_published_wavelength_grid(public):
    with (
        np.load(cli.ROOT / "docs/non_xas/si.npz") as archive,
        spectra.connect(public) as con,
    ):
        rows = list(spectra.find(con, scan_id="si-aspnes-studna-1983"))
        assert {row["channel"] for row in rows} == {"n", "k"}
        for row in rows:
            m, x, y = spectra.read(con, row["id"])
            assert (m["axis"], m["x_unit"], m["y_unit"]) == ("wavelength", "μm", "1")
            assert m["license"] == "CC0-1.0"
            assert m["sha256"] == m["conditions"]["table_sha256"]
            assert (
                m["conditions"]["table_sha256"]
                == json.loads(archive["sources"].item())["Aspnes.yml"]
            )
            np.testing.assert_array_equal(x, archive["nk"][:, 0])
            np.testing.assert_array_equal(
                y, archive["nk"][:, {"n": 1, "k": 2}[m["channel"]]]
            )


def test_refuse_ambiguous_or_unreviewed_positions(tmp_path, monkeypatch):
    source = json.loads((cli.ROOT / "docs/non_xas/nist.json").read_bytes())
    pair = source["Ne"]["lines"]
    pair["KL3"]["direct_unc_eV"] += 0.1
    with pytest.raises(ValueError, match="Ne blend"):
        list(non_xas._transitions("Ne", pair))
    for factory in [non_xas.iter_xps, non_xas.iter_xes]:
        m, x, y = next(factory())
        with pytest.raises(ValueError, match="redistribution"):
            freeze.freeze([(m, x + 0.1, y)], tmp_path / "altered")
        with pytest.raises(ValueError, match="redistribution"):
            freeze.freeze(
                [(dict(m, citation="other"), x, y)], tmp_path / "wrong-source"
            )
    monkeypatch.setattr(non_xas, "_ROOT", tmp_path)
    (tmp_path / "nist.json").write_text(json.dumps(source))
    with pytest.raises(ValueError, match="changed experimental source"):
        list(non_xas.iter_xes())


def test_core65_identity_ignores_theory_but_protects_facts(tmp_path, monkeypatch):
    def records():
        return [spectra.describe(*row)[0] for row in non_xas.iter_xps()]

    baseline = records()
    data = json.loads((non_xas._ROOT / "xps.json").read_bytes())
    monkeypatch.setattr(non_xas, "_ROOT", tmp_path)
    path = tmp_path / "xps.json"
    data["source_sha256"] = {}
    site = data["molecules"]["ethane"]["lines"]["C1s"]
    site["binding_eV"] += 0.3
    path.write_text(json.dumps(data))
    assert records() == baseline
    for obj, key in (
        (site, "experiment_eV"),
        (site, "reference"),
        (data, "table_sha256"),
        (data, "coordinates_sha256"),
    ):
        value = obj[key]
        obj[key] = 0.0 if key == "experiment_eV" else "changed"
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="CORE65"):
            records()
        obj[key] = value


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
        assert len(list(spectra.find(con, technique="RIXS"))) == 10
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
        (dict(axis="wavelength", x_unit="m"), [1, 2], [0, 1]),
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


def test_heavy_xes_protects_measurements_independently_of_predictions(
    tmp_path, monkeypatch
):
    expected = non_xas._heavy_xes()
    for sub in ("nist_next/nist.json", "nist_poles/independent.json"):
        p = tmp_path / sub
        p.parent.mkdir()
        p.write_bytes((cli.ROOT / "docs" / sub).read_bytes())
    monkeypatch.setattr(non_xas, "_ROOT", tmp_path / "non_xas")
    archive = tmp_path / "nist_poles/independent.json"
    data = json.loads(archive.read_bytes())
    row = data["refs"]["Hg"]["lines"]["KL2"]
    row["theory_eV"] += 1
    archive.write_text(json.dumps(data))
    assert (
        non_xas._heavy_xes()["Hg"]["lines"]["KL2"]["direct_eV"]
        == expected["Hg"]["lines"]["KL2"]["direct_eV"]
    )
    row["direct_unc_eV"] += 1
    archive.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Direct fact"):
        non_xas._heavy_xes()


def test_atomic_positions_only(public, tmp_path, monkeypatch):
    rows = list(atomic.iter_records())
    assert len(rows) == 22
    with spectra.connect(public) as con:
        for m, x, y in rows:
            saved, position, intensity = spectra.read(con, m["id"])
            assert intensity is y is None
            assert saved["x_unit"] == "nm" and saved["conditions"] == m["conditions"]
            assert "recommended_f" not in saved["conditions"]
            np.testing.assert_array_equal(position, x)
    freeze.freeze(rows, tmp_path / "test")
    p = tmp_path / "changed.json"
    p.write_text(atomic.FACTS.read_text().replace("58.43339", "58.43340"))
    monkeypatch.setattr(atomic, "FACTS", p)
    with pytest.raises(ValueError, match="changed ASD"):
        list(atomic.iter_records())


def test_ce_n2_public_observations(public):
    obs = json.loads((ce_n2.ROOT / "ce_lines.json").read_text())
    csv = np.loadtxt(ce_n2.ROOT / "rixs_n2.csv", delimiter=",", skiprows=1)
    with spectra.connect(public) as con:
        for m, x, y in ce_n2.iter_records():
            saved, axis, values = spectra.read(con, m["id"])
            assert saved == spectra.describe(m, x, y)[0]
            np.testing.assert_array_equal(axis, x)
            if y is None:
                assert values is None and m["signal"] == "position"
            else:
                np.testing.assert_array_equal(values, y)
        for i, j, nm in obs["pairs_nm"]:
            m, x, _ = spectra.read(con, f"asd-ce-3-{i}-{j}")
            assert m["conditions"]["assignment"] == "inferred"
            assert x[0] == nm and m["sha256"] == obs["line_sha256"]
        for source, unit, pair in (
            ("yag-xu-2007", "nm", [460, 340]),
            ("yag-assylbayev-2025", "eV", [2.7, 3.65]),
        ):
            bands = list(spectra.find(con, scan_id=source))
            assert [b["x_min"] for b in bands] == pair
            assert all(
                b["x_unit"] == unit and b["conditions"]["approximate"] for b in bands
            )
        energies = [401.75, 401.35, 401.10, 401.00, 400.90, 400.75]
        scans = list(spectra.find(con, technique="RIXS", material="N2"))
        for i, m in enumerate(reversed(scans), 1):
            assert m["conditions"]["incident_eV"] == energies[i - 1]
            assert m["conditions"]["digitized"] and m["n"] == 144
            _, x, y = spectra.read(con, m["id"])
            np.testing.assert_array_equal(x, csv[:, 0])
            np.testing.assert_array_equal(y, csv[:, i])
            assert min(y) < 0
        assert len(scans) == len(energies)


def test_ce_n2_provenance_limits(tmp_path, monkeypatch):
    # An inferred line assignment cannot be silently upgraded to a NIST ID.
    m, x, _ = next(ce_n2.positions())
    m["conditions"]["assignment"] = "reported"
    with pytest.raises(ValueError, match="unreviewed"):
        freeze.freeze([(m, x, None)], tmp_path / "bad")
    for filename in ("ce_lines.json", "yag_transfer.json", "rixs_n2.csv"):
        (tmp_path / filename).write_bytes((ce_n2.ROOT / filename).read_bytes())
    monkeypatch.setattr(ce_n2, "ROOT", tmp_path)
    for path in tmp_path.iterdir():
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="changed observation"):
            list(ce_n2.iter_records())
        path.write_bytes(original)
