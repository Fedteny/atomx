"""Keep the public atlas tied to the same samples, methods and energy references."""

import hashlib
import json

import numpy as np
import pytest

from docs.spectra_atlas import build, collect


@pytest.fixture(scope="module")
def atlas():
    return build.payload()


def test_no_silent_cohort_changes(atlas):
    assert len(atlas["edges"]) == 22
    assert sum(len(e["methods"]) for e in atlas["edges"]) == 62
    main, detached, strict = atlas["groups"]
    assert [g["count"] for g in (main, detached, strict)] == [19, 11, 4]
    assert main["r"]["wins"] == [18, 19]
    assert detached["r"]["wins"] == [10, 11]
    assert strict["r"]["wins"] == [4, 4]
    assert strict["branching_error"]["wins"] == [2, 4]
    assert {atlas["edges"][i]["name"] for i in strict["indices"]} == {
        "NiO",
        "rutile-TiO2",
    }
    assert all(atlas["edges"][i]["variant"] == "FP-Aci" for i in main["indices"])
    assert [e["name"] for e in atlas["edges"] if len(e["methods"]) == 1] == [
        "LiCoO2"
    ] * 2
    np.testing.assert_allclose(
        main["r"]["means"], [0.87461, 0.79767, 0.40261], atol=5e-6, rtol=0
    )


def test_signed_comparison_and_failures(atlas):
    rows = np.array(list(atlas["cu"]["cases"].values()))
    assert rows.shape == (17, 2, 3)
    assert (rows[:, :, 0] < rows[:, :, 1]).sum(0).tolist() == [8, 17]
    assert (rows[:, :, 0] < rows[:, :, 2]).sum(0).tolist() == [17, 17]
    assert len(atlas["nio"]["feff10"]) == 11
    assert [
        sum(v["passed"] for v in cases.values()) for cases in atlas["nio"].values()
    ] == [0, 0, 0, 2]
    assert atlas["nio"]["dynamic_full"]["300"]["matched"] == 0
    assert atlas["fe"] == pytest.approx(3.81342829)
    assert abs(atlas["fe"] - 3.51) > abs(3.55 - 3.51)


def test_s1_identity_and_rounding():
    header = "Table S1: Core-level binding energies\n"
    line = "example    C    C1s    101.0 −0.01  101.4 0.39 100.1 −0.91  101.01  8\n"
    site = {("example", "C"): 101.01}
    diff, printed = collect.read_s1(header + line, site)["example", "C"]
    np.testing.assert_allclose(diff, printed)
    for text in [header, header + line * 2, header + line.replace("C1s", "O1s")]:
        with pytest.raises(ValueError):
            collect.read_s1(text, site)
    with pytest.raises(AssertionError):
        collect.read_s1(header + line.replace("101.01", "101.00"), site)


def test_xps_subset(atlas):
    values = atlas["xps"]
    np.testing.assert_allclose(
        [v["mae"] for v in values],
        [0.115929, 0.088079, 0.247143, 0.240714, 0.333571],
        atol=1e-6,
    )
    assert all(x["max_error"] > 0.22 for x in values)
    assert max(abs(x["mae"] - x["printed_error_mae"]) for x in values[2:]) < 0.00072
    for name, item in zip(("core65", "basis"), values[:2], strict=True):
        ref = json.loads((build.TIER / "xps" / f"{name}.json").read_text())
        assert ref["score"]["lines"] == 14 and ref["score"]["mae_eV"] == pytest.approx(
            item["mae"]
        )


def test_publishable_snapshot_and_chart(atlas):
    assert dict(atlas["counts"]) == {"同测": 14, "实验": 11, "外码": 9, "待验": 5}
    assert len(atlas["panels"]) == 14
    assert [len(row["series"][0]) for row in atlas["panels"]] == [46] * 6 + [214] * 8
    for new, old in zip(atlas["panels"][6:10], atlas["panels"][10:], strict=True):
        assert new["series"][:2] == old["series"][:2]
        assert new["series"][3] == old["series"][3]
        assert new["R"][1] == old["R"][1]
        assert new["R"][0] < old["R"][0]
    matched = build.read(build.HERE / "matched.json")
    for path, sha in matched["sources"].items():
        assert (
            hashlib.sha256((build.HERE.parents[1] / path).read_bytes()).hexdigest()
            == sha
        )
    page = build.page()
    assert page == (build.HERE / "index.html").read_text()
    assert "@@DATA@@" not in page and "<script src=" not in page
