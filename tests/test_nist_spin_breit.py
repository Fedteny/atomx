"""K-vacancy checks for fixed-orbital transverse and finite-mass shifts."""

import json
from pathlib import Path

import numpy as np
import pytest

from atomx.config.csf import enumerate_jj_csfs
from docs.nist_spin import breit


def archived():
    return json.loads(Path(breit.__file__).with_suffix(".json").read_bytes())


def test_2p5_resolves_j_before_a_single_csf_expectation():
    candidates = enumerate_jj_csfs("1s2 2s2 2p5")
    assert len(candidates) == 2
    for candidate in candidates:
        hole = {1: "L2", 3: "L3"}[candidate.total_J2]
        assert breit.csf_for(candidate.subshells, hole).total_J2 == candidate.total_J2
        with pytest.raises(ValueError, match="one-hole"):
            breit.csf_for(candidate.subshells, "L3" if hole == "L2" else "L2")


def test_spinor_identity_includes_the_small_component_and_radial_label():
    data = {(1, -1): ([0.9], [0.1], 1), (2, -1): ([0.1], [0.9], 2)}
    reference = breit.spinor_hash(data)
    assert reference == breit.spinor_hash(dict(reversed(list(data.items()))))
    for key, wave in [
        ((2, -1), ([0.1], [-0.9], 2)),
        ((3, -1), ([0.1], [0.9], 2)),
        ((2, -1), ([0.1], [0.9], 1)),
    ]:
        assert breit.spinor_hash({(1, -1): data[1, -1], key: wave}) != reference


def test_archived_panel_matches_independent_total_energy_differences():
    result = breit.run(replay=archived())
    assert result["numerical_pass"]
    old = json.loads(breit.OLD.read_bytes())
    assert set(result["summary"]["corrected"]["signed_error_eV"]) == set(
        breit.xes.PANEL
    ) - {"Ne"}
    for tag, comparison in (("baseline", "full"), ("nist_theory", "nist")):
        for key, expected in old["summary"][comparison].items():
            assert result["summary"][tag][key] == pytest.approx(expected, abs=1e-10)
    for element, grids in result["cases"].items():
        for n, case in grids.items():
            assert case["mass_me"] == pytest.approx(
                case["mass_number"] * 1822.88849, rel=1e-8
            )
            energies = {}
            for hole, state in case["states"].items():
                previous = old["cases"][element][n]["states"][hole]
                assert state["terms_Ha"] == pytest.approx(
                    previous["terms_Ha"], abs=1e-9
                )
                # Keep the original DF and both radiative terms. Remove the
                # whole static transverse term before inserting the new one.
                energy = sum(state["terms_Ha"][k] for k in ("DF", "SE", "VP"))
                energy += (
                    state["finite_Ha"]
                    + state["delta_Ha"]["nms"]
                    + state["delta_Ha"]["sms"]
                )
                energies[hole] = energy
                assert state["static_Ha"] == pytest.approx(state["zero_Ha"], abs=1e-8)
                assert state["delta_Ha"]["nms"] > 0
            for key, line in case["lines"].items():
                expected = (energies["K"] - energies[key[1:]]) * breit.HARTREE_EV
                assert line["corrected_eV"] - expected == pytest.approx(
                    line["static_minus_dbsr_eV"] * -1, abs=1e-8
                )
                assert (line["direct_eV"] is None) == (element == "Ne")
            assert case["splitting"]["corrected_eV"] == pytest.approx(
                case["lines"]["KL3"]["corrected_eV"]
                - case["lines"]["KL2"]["corrected_eV"]
            )


def test_archive_rejects_drift_and_double_counting():
    bad = archived()
    bad["sources"].clear()
    with pytest.raises(ValueError, match="source drift"):
        breit.run(replay=bad)
    bad = archived()
    state = bad["cases"]["Ar"]["120"]["states"]["L2"]
    state["delta_Ha"]["freq"] = state["finite_Ha"]
    with pytest.raises(AssertionError):
        breit.run(replay=bad)
    bad = archived()
    bad["cases"]["Kr"]["160"]["states"]["K"]["occupation"]["1s1/2"] = 2
    with pytest.raises(ValueError, match="vacancy"):
        breit.run(replay=bad)


def test_live_ne_l3_crosschecks_both_contractions():
    name = "Ne"
    z, mass, config = breit.xes.PANEL[name]
    method = breit.DiracFock(
        nuclear=breit.NuclearModel.FERMI,
        nuclear_mass_number=mass,
        basis_order=11,
        breit=True,
        qed=True,
        core_hole_stationary=True,
    )
    result, state = breit.ke._state(z, breit.ke._parent(z, config), "L3", method, 120)
    checked = breit.operators(result, "L3", mass * breit.U_ME)
    previous = archived()["cases"]["Ne"]["120"]["states"]["L3"]
    assert breit.check_state(state, previous) <= 1e-9
    assert checked["J2"] == 3
    assert abs(checked["static_minus_dbsr_Ha"]) < 1e-5
    assert max(np.abs(list(checked["csf_minus_trace_Ha"].values()))) < 1e-8
    assert checked["delta_Ha"] == pytest.approx(
        previous["delta_Ha"], rel=1e-8, abs=1e-12
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Finite transverse exchange plus recoil does not beat NIST on all three metrics",
)
def test_nist_theory_challenge():
    assert breit.run(replay=archived())["beats"]["nist_theory"]
