"""Published two-electron QED controls, branch identity and measured failures."""

import json

import numpy as np
import pytest

from atomx.properties.transitions import kl_screened as se
from docs.nist_continuum import qed


@pytest.fixture(scope="module")
def archive():
    with (qed.HERE / "qed.json").open() as f:
        return json.load(f)


def test_tabulation_and_exact_charge_only():
    assert se.CHARGES == (12, 14, 16, 18, 20, 30, 40, 50, 60, 70, 80, 83, 90, 92, 100)
    tab = se.spherical_shell(18)
    assert tab.f[0] == -1.8097
    assert tab.f[-1] == 0.04266
    assert tab.uncertainty[-1] == pytest.approx(3e-5)
    assert tab.matrix_eV[[0, 7]] == pytest.approx([-0.1116, 0.0026], abs=0.00005)
    for z in (54, 56, 17, 16.0, "16", True):
        with pytest.raises(ValueError):
            se.spherical_shell(z)


def test_jj_phase_and_non_diagonal_mixing():
    # Eq. (4) in the nonrelativistic limit. Every diagonal entry differs
    # from the corresponding mixed energy.
    v = np.array([-90, -24, -25, -22, -21, -20, -22, np.sqrt(2.0)])
    values, weights = se.he_like_levels(v)
    assert values[4:6] == pytest.approx([-22, -19])
    assert weights == pytest.approx([2 / 3, 1 / 3])
    v[-1] *= -1
    np.testing.assert_allclose(se.he_like_levels(v)[0], values)
    # A relative sign change in just the radiative term is observable.
    assert se.he_like_levels(v + se.spherical_shell(18).matrix_eV)[0][
        5
    ] != pytest.approx(
        se.he_like_levels(v * np.r_[np.ones(7), -1] + se.spherical_shell(18).matrix_eV)[
            0
        ][5]
    )
    for invalid in (v[:-1], v + 1j, np.full(8, np.nan), np.zeros(8)):
        with pytest.raises(ValueError):
            se.he_like_levels(invalid)


def test_angular_trace_and_one_hole_pair_count():
    # A constant pair interaction counts the 8 pairs in the K hole
    # and 1+14 in each L hole, ignoring all L-L pairs.
    ones = np.r_[np.ones(7), 12.5]
    np.testing.assert_array_equal(se.closed_core_trace(ones), [2, 2, 2])
    np.testing.assert_array_equal(se.one_s_pair_subset(ones), [8, 15, 15])
    rows = qed.pair_audit()
    assert max(v["max_m_error_F"] for v in rows.values()) < 1e-11
    assert sum(v.get("li_ok", False) for v in rows.values()) == 3
    np.testing.assert_allclose(
        se.closed_core_trace(se.spherical_shell(40).f)[::2],
        [-0.3968, -0.1353],
        rtol=0,
        atol=0.0002,
    )
    with pytest.raises(ValueError):
        qed.m_scheme(ones, "K", 3)


def test_omit_controls_and_do_not_duplicate_loops(archive):
    z = 18
    data = archive["inputs"][str(z)]
    tab = se.spherical_shell(z)

    def build(row):
        return qed.assemble(z, row, row["dirac"], tab.matrix_eV)

    # No total, 2-electron total or later paper is used to predict levels.
    reduced = {
        k: v
        for k, v in data.items()
        if not (k.endswith("check") or "2018" in k or "2022" in k)
    }
    assert build(reduced) == build(data)
    np.testing.assert_allclose(
        build(data)["levels_eV"],
        -np.array(data["ionization_check"]),
        rtol=0,
        atol=0.0005,
    )
    with pytest.raises(ValueError):
        build(archive["inputs"]["16"])
    extra = build(reduced | {"vp": np.array(reduced["vp"]) + tab.matrix_eV})
    assert abs(extra["lines_eV"]["z"] - build(data)["lines_eV"]["z"]) > 0.09
    with pytest.raises(ValueError):
        qed.line_scores({"Ar_z": 3104.1})


def test_archive_and_cross_contraction(archive):
    assert archive["inputs_sha256"] == qed.digest(archive["inputs"]) == qed.INPUT_DIGEST
    assert archive["raw_sha256"] == qed.digest(archive["raw"])
    assert archive["source_sha256"] == qed.fingerprints()
    score = qed.report(archive["inputs"], archive["raw"])
    assert all(score["gates"][k] for k in ("source", "numerical", "lithium", "point"))
    assert score["ar_2018"]["closure_meV"] < 1e-7
    assert score["ar_2018"]["components_meV"]["interaction"]["w"] == pytest.approx(
        1.32228, abs=0.0001
    )
    panels = score["panel"]
    for k, v in panels.items():
        assert v["mae_meV"] == pytest.approx(
            archive["report"]["panel"][k]["mae_meV"], abs=1e-7
        )
    assert panels["bound"]["within_2u"] == 3
    assert panels["bound"]["mae_meV"] == pytest.approx(13.21605, abs=0.0001)
    assert (
        panels["external"]["mae_meV"]
        < panels["bound"]["mae_meV"]
        < panels["model"]["mae_meV"]
        < panels["off"]["mae_meV"]
    )
    with pytest.raises(ValueError):
        qed.report(archive["inputs"], archive["raw"][:-1])


def test_live_atomx_radial_and_spectral_response(archive):
    row = qed.calculate(16, 120)
    assert row["point_error_meV"] < 0.01
    assert row["ls_error_Ha"] < 1e-10
    calculated = qed.score_grid(row, archive["inputs"]["16"])
    assert calculated["numerical"]["delta_tangent_trace_F"] < 1e-7
    assert calculated["numerical"]["delta_tangent_meV"] < 0.05
    np.testing.assert_allclose(
        calculated["model_F"],
        archive["report"]["grids"]["16_120"]["model_F"],
        rtol=0,
        atol=2e-5,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ar 1s differs by 0.503 meV from Table VI",
)
def test_historical_dirac_gate(archive):
    assert archive["report"]["max_numerical"]["dirac_meV"] < 0.5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="A static orbital response does not reproduce two-electron QED",
)
def test_model_screening(archive):
    assert archive["report"]["model_pass_count"] == 16


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Three absolute lines miss 1 experimental uncertainty",
)
def test_reference_free_experiment(archive):
    assert archive["report"]["panel"]["bound"]["within_1u"] == 3
