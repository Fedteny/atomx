"""Live experimental gates. Keep unresolved accuracy targets explicit."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.reference_data import spectra
from docs.branch_physics import ce, rixs_n2, transfer
from scripts import experimental_spectra

EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "branch_physics"


@pytest.fixture(scope="module")
def ion():
    return ce.compare(50)


def test_ce_lines_and_crystal_controls(ion):
    ref = json.loads((EVIDENCE / "ce_lines.json").read_text())
    assert len(ref["pairs_nm"]) == 3
    for i, j, nm in ref["pairs_nm"]:
        expected = ref["levels_cm1"][j] - ref["levels_cm1"][i]
        assert abs(1.0e7 / nm - expected) < 1.0
        assert ion["lines"][f"{i}-{j}"]["measured_nm"] == nm
    assert ion["order32_rel"] < 1.0e-10 and ion["scalar_rel"] < 1.0e-10
    assert ion["extrapolated_5d_rel"] > 0.05
    assert ion["length"]["min_5d_in_upper"] > 0.98
    assert abs(ion["length"]["peak_g"]) > 1.0e-7
    yag = ion["yag"]
    assert yag["even"]["max_abs_local_g"] == 0.0
    assert yag["full"]["max_abs_local_g"] > 1.0e-6
    assert (
        max(yag["relative_residual_" + k] for k in ("intensity", "differential"))
        < 1.0e-10
    )
    assert len(yag["with_monopole"]["oscillator_strength"]) == 5
    # The 5d tails sample a smaller repulsion than the compact 4f orbitals.
    assert np.all(
        np.array(yag["with_monopole"]["bands_cm1"]) < yag["full"]["bands_cm1"]
    )


@pytest.fixture(scope="module")
def combined(tmp_path_factory):
    db = tmp_path_factory.mktemp("ce") / "published.sqlite"
    spectra.create(db, experimental_spectra.records())
    return {route: transfer.evaluate(db, route, 50)[0] for route in ("df", "gw")}


def test_ce_iv_absolute_lines(ion, combined):
    # Keep the original DF control. Compare each new pole difference to the
    # same observed vacuum wavelength, independently read from the public DB.
    old, new = combined["df"]["lines"], combined["gw"]["lines"]
    assert old.keys() == new.keys() == ion["lines"].keys()
    for key, line in new.items():
        assert line["observed_cm1"] == 1e7 / ion["lines"][key]["measured_nm"]
        assert old[key]["theory_cm1"] == pytest.approx(
            ion["lines"][key]["theory_cm1"], abs=1e-8, rel=0
        )
        assert abs(line["relative"]) < 0.01
        assert abs(line["relative"]) < abs(old[key]["relative"])


def test_yag_response_on_both_specimens(ion, combined):
    np.testing.assert_allclose(
        combined["df"]["yag"]["o8"]["bands_cm1"],
        ion["yag"]["with_monopole"]["bands_cm1"],
        rtol=0,
        atol=1e-8,
    )
    for run in combined.values():
        host = run["yag"]
        f = np.array(host["induced"]["oscillator_strength"])
        assert f.shape == (5,) and np.isfinite(f).all() and np.min(f) >= 0
        assert np.min(f[:2]) > 0
        for sample in (transfer.PRIMARY, transfer.SECOND):
            updated = host["induced"][sample]
            for name in ("o8", "static"):
                previous = host[name][sample]
                assert np.all(
                    np.abs(updated["relative"]) < np.abs(previous["relative"])
                )
                assert abs(updated["spacing_error_cm1"]) < abs(
                    previous["spacing_error_cm1"]
                )


@pytest.mark.parametrize("route", ["df", "gw"])
@pytest.mark.parametrize("sample", [transfer.PRIMARY, transfer.SECOND])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Periodic polarized Ce:YAG still misses the two 1% absorption targets",
)
def test_yag_lowest_two_bands(combined, route, sample):
    pair = combined[route]["yag"]["induced"][sample]
    assert np.max(np.abs(pair["relative"])) < 0.01


@pytest.fixture(scope="module")
def nitrogen():
    return rixs_n2.score()


def test_rixs_independent_n2_scans(nitrogen):
    row = nitrogen
    assert len(row["incident_eV"]) == 6 and row["samples_per_scan"] == 105
    assert row["mean_coherent_r"] > 0.9
    assert row["mean_coherent_r"] > row["mean_two_step_r"]
    assert row["max_delta_r_refined"] < 1.0e-6
    assert len(row["peaks"]) == 21


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="401.35 eV loses shape agreement"
)
def test_rixs_no_scan_regresses(nitrogen):
    assert np.all(np.array(nitrogen["coherent_r"]) >= nitrogen["two_step_r"])


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="N2 peak MAE larger by ~3 meV"
)
def test_rixs_peak_mae(nitrogen):
    mae = nitrogen["peak_mae_meV"]
    assert mae["coherent_eV"] <= mae["two_step_eV"]
