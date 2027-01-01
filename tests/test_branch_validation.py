"""Live experimental gates. Keep unresolved accuracy targets explicit."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce, rixs_n2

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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Independent Ce IV lines miss the 1% target",
)
def test_ce_iv_absolute_lines(ion):
    assert ion["all_lines_within_one_percent"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="O8 cluster misses both Ce:YAG absorption bands",
)
def test_yag_lowest_two_bands(ion):
    assert max(abs(np.array(ion["yag"]["with_monopole"]["relative_first_two"]))) < 0.01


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
