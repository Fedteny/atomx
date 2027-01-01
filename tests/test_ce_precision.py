"""Absolute alignment, sample identities and numerical controls at ns=120."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_joint, ce_oxygen, ce_precision, ce_vertex, transfer
from scripts.experimental_sources import ce_efg, ce_mg


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    db = tmp_path_factory.mktemp("panel") / "observations.sqlite"
    data = json.loads(Path(ce_precision.__file__).with_suffix(".json").read_bytes())
    assert data["studies"] == {"paterek": ce_efg.build(db), "zapadlik": ce_mg.read(db)}
    return data, ce_vertex.score(data["ion"], db)


def test_absolute_gas_positions(panel):
    d, obs = panel
    ion = d["ion"]
    assert (ion["ns"], ion["lmax"], ion["cutoff_Ha"]) == (120, 20, 3200)
    assert len(ion["states"]) == 4 and len(ion["lines"]) == 3
    assert sum(s["poles"] for s in ion["states"]) == ion["pole_slots"]
    assert ion["max_moment_relative_error"] < 1e-10
    assert max(d["check_100"].values()) < 1e-10
    err = []
    for k, x in ion["lines"].items():
        ref = obs["asd-ce-3-" + k]
        err.append(abs(x["theory_cm1"] - ref))
        assert err[-1] < 0.01 * ref
    assert np.mean(err) == pytest.approx(ion["mae_cm1"], abs=1e-8, rel=0)


def test_samples_and_matching(panel):
    data, obs = panel
    old = json.loads(ce_precision.BASE.read_bytes())
    for name, bases in (("results", ce_oxygen.BASIS), ("controls", ce_joint.ORBITALS)):
        assert tuple(data[name]) == bases
        for b, row in data[name].items():
            if name == "controls":
                assert row["geometry"]["case"] == "Ce"
                ref = row["reference"]
            else:
                ref = row["references"]["polarized"]
                assert (
                    ref["basis_sha256"]
                    == old["results"][b]["references"]["polarized"]["basis_sha256"]
                )
            ghost = row["ghost"]["reference"]
            assert (ref["electrons"], ghost["electrons"]) == (106, 26)
            assert ref["nao"] == ghost["nao"] and ref["naux"] == ghost["naux"]
            assert max(ref["gradient_Ha"], ghost["gradient_Ha"]) < 1e-6
            assert set(row["bands"]) == {"original", "counterpoise"}
            for pred in row["bands"].values():
                bands = pred["bands_cm1"]
                assert len(bands) == len(pred["oscillator_strength"]) == 5
                assert np.min(pred["oscillator_strength"]) >= 0
                recomputed = ce_precision.score(bands, obs, data["studies"])
                assert {s: pred[s] for s in recomputed} == recomputed
                for key, nm in (("paterek", [450, 340]), ("zapadlik", [458, 340])):
                    np.testing.assert_allclose(
                        pred[key]["relative"],
                        np.array(bands[:2]) * nm / 1e7 - 1,
                        atol=1e-12,
                        rtol=0,
                    )


@pytest.mark.parametrize("source", [transfer.PRIMARY, transfer.SECOND, "paterek"])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="absolute QZVP Ce(III) band still outside 1%",
)
def test_low_bands(panel, source, index):
    row = panel[0]["results"]["def2-qzvp"]["bands"]["counterpoise"]
    assert abs(row[source]["relative"][index]) < 0.01
