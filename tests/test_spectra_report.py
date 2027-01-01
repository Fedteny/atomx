"""Recompute benchmark panels without requiring the PDF font stack in CI."""

import json

import numpy as np

from docs.spectra_atlas import evidence


def test_atlas_inputs_and_score_grids():
    old = evidence.read("spectra_atlas/evidence.json")
    assert evidence.inputs() == old["sha256"]
    r = evidence.evidence()
    assert len(r["cohort"]) == len(set(r["cohort"])) == 37
    assert r["groups"][0]["r"]["wins"] == [18, 19]
    assert r["edges"]["Cu metal"][1] < r["edges"]["Cu metal"][2]
    for series in (r["si"], r["cu"], r["n2"], r["film"], *r["la"].values()):
        assert np.all(np.diff(series[0]) > 0)
        assert np.isfinite(series).all()
    assert len(r["la"]) == 4 and len(r["si"][0]) == 46
    for name in ("si", "cu", "n2", "film"):
        np.testing.assert_allclose(r[name], old["data"][name], rtol=1e-11, atol=1e-11)
    for tag, lines in r["la"].items():
        np.testing.assert_array_equal(lines, old["data"]["la"][tag])
    assert json.loads(json.dumps(r["edges"])) == old["data"]["edges"]
    pdf = (evidence.HERE / "atomx_spectra_zh.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
