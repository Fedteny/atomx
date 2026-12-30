"""Geometry, disorder, signed returns and frozen Cu three-site gate."""

import json

import numpy as np
import pytest

from scripts import cu_k_focus as focus

REPORT = focus.bend.DOCS / "spectra_tier2/focus"


def test_complete_signatures_and_degeneracies():
    counts = focus.audit_counts()
    assert counts["signatures"] == 40
    assert counts["directed_by_order_3_to_6"] == {
        "short": [36, 24, 0, 0],
        "revisit": [0, 48, 120, 72],
        "axis": [18, 12, 0, 0],
        "unequal": [72, 48, 0, 0],
    }
    assert (
        sum(sum(counts) for counts in counts["directed_by_order_3_to_6"].values())
        == 450
    )


def test_asymmetric_conditional_and_revisit_variances():
    for line in focus.lines():
        left, right, span = focus.debye.correlated_debye_msrd(
            [line.b, line.c, line.b + line.c]
        )
        cross = (left + span - right) / 2
        precision = np.linalg.inv([[left, cross], [cross, span]])
        var, ms = focus.thermal(line, 293.0)
        assert var == pytest.approx(1 / precision[0, 0], abs=1e-14, rel=0)
        for route, predicted in zip(line.routes, ms, strict=True):
            points = line.positions([0.0])[0, list(route.path)]
            expected = focus.debye.correlated_debye_path_msrd(points)
            assert predicted == pytest.approx(expected, rel=0, abs=1e-14)
            if route.group == "revisit":
                assert predicted > span
            else:
                assert predicted == pytest.approx(span, rel=0, abs=1e-14)


@pytest.mark.parametrize("line", focus.lines(), ids=["nearest", "axis", "unequal"])
def test_complex_bend_against_independent_ordered_sum(line):
    # At this displacement every retained route still lies inside 8 Å.
    # Compare the bent scattering kernel to the host with matching per-leg
    # damping on both sides. This is only an operator check, not the thermal model.
    p = np.array([2.1, 4.4])
    decay = np.array([0.12, 0.16])
    d = np.array(
        [
            [[0.35, -0.17, 0.21], [-0.31, 0.42, 0.15], [0.23, -0.16, -0.35]],
            [[-0.14, 0.34, 0.31], [0.22, 0.21, -0.43], [0.32, -0.42, 0.17]],
        ]
    )
    shift = [0.17]
    points = line.positions(shift)[0]
    raw = focus._waves(line, shift, p, d, decay)[0].real
    reference = np.zeros((4, len(p)))
    result = np.zeros_like(reference)
    for j, route in enumerate(line.routes):
        x = points[list(route.path)]
        lengths = np.linalg.norm(np.roll(x, -1, axis=0) - x, axis=1)
        assert lengths.sum() < 16
        weight = np.exp(-(p**2) * sum(focus.debye.correlated_debye_msrd(lengths)))
        result[len(x) - 3] += route.count * weight * raw[j]
    for source in sorted({r.path[0] for r in line.routes}):
        (count,) = {r.count for r in line.routes if r.path[0] == source}
        a, b = sorted(set(range(3)) - {source})
        equilibrium = np.abs(line.z - line.z[source])
        kinds = np.where(equilibrium == 0, 0, np.where(equilibrium < 3.0, 1, 2))
        for sign, ix in ((1, [source, a, b]), (-1, [source, a]), (-1, [source, b])):
            part = focus.closed_paths.closed_paths(
                points[ix], p, d[:, kinds[ix]], decay, half_length_A=8.0, max_legs=6
            )["leg"]
            reference += sign * count * part[1:]
    np.testing.assert_allclose(result, reference, rtol=0, atol=1e-13)


def test_correction_contract_and_replay():
    table = np.loadtxt(REPORT / "prediction.csv", delimiter=",", skiprows=1)
    phase = tuple(a[::30] for a in focus.predict.inputs(focus.predict.COMPACT)[1])
    for t in (11, 293):
        rows = table[table[:, 0] == t][::30]
        delta = focus.correction(t, *phase)
        np.testing.assert_allclose(delta, rows[:, 4] - rows[:, 2], atol=1e-13, rtol=0)
        np.testing.assert_allclose(delta, rows[:, 5:].sum(1), atol=1e-13, rtol=0)
    p, d, kappa = phase
    for args in (
        (p, d[:, :2], kappa),
        (-p, d, kappa),
        (p, d, -kappa),
        (p, d + 1j, kappa),
    ):
        with pytest.raises(ValueError, match="invalid Cu"):
            focus.correction(293, *args)
    with pytest.raises(ValueError):
        focus.correction(-1, *phase)


def test_replay_scores_and_signed_decomposition():
    raw = json.loads((REPORT / "report.json").read_text())
    table = REPORT / "prediction.csv"
    assert focus.bend.foil.sha256(table) == raw["sha256"]["prediction.csv"]
    x = np.loadtxt(table, delimiter=",", skiprows=1).reshape(10, 61, 9)
    baseline, feff = focus.bend.baseline()
    np.testing.assert_array_equal(x[:, :, 2], baseline)
    np.testing.assert_array_equal(x[:, :, 1], np.broadcast_to(focus.K, (10, 61)))
    np.testing.assert_array_equal(
        x[:, :, 0], np.broadcast_to(focus.bend.series.T[:, None], (10, 61))
    )
    short = np.loadtxt(focus.BASE_60, delimiter=",", skiprows=1).reshape(10, 61, -1)
    np.testing.assert_allclose(x[:, :, 3], short[:, :, 4], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        x[:, :, 4], baseline + x[:, :, 5:].sum(2), atol=1e-15, rtol=0
    )
    assert focus.acceptance(raw["scores"]) == raw["acceptance"]
    for row in raw["scores"].values():
        for window in row.values():
            dr = window["expanded"]["R"] - window["short"]["R"]
            assert dr == pytest.approx(
                sum(window["by_group"].values()), abs=1e-13, rel=0
            )
            assert dr == pytest.approx(
                window["norm_term"] + window["angle_term"], abs=1e-13, rel=0
            )
    if focus.bend.foil.ARCHIVE.exists():
        targets = focus.bend.series.targets(focus.bend.foil.ARCHIVE)
        for i, t in enumerate(focus.bend.series.T):
            replay = focus.compare(baseline[i], feff[i], x[i, :, 5:].T, targets[i])
            for label, row in replay.items():
                for model in ("linear", "short", "expanded", "feff"):
                    assert row[model] == pytest.approx(
                        raw["scores"][str(t)][label][model], abs=1e-13, rel=0
                    )


def test_angular_diagnostic_signs():
    raw = json.loads((REPORT / "report.json").read_text())
    check = raw["checks"]["angular_61"]
    assert check["signs_stable"]
    assert len(check["delta_R"]) == 10
    for label, row in check["delta_R"].items():
        key, window = label.rsplit("_", 1)
        assert raw["scores"][key][window]["delta_R"] == row["l12"]
        assert row["l12"] * row["l14"] > 0
        assert row["l14"] - row["l12"] == row["change"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="All three-site bends worsen individual Cu foil and APS residuals versus 60 paths",
)
def test_joint_experimental_gate():
    raw = json.loads((REPORT / "report.json").read_text())
    assert focus.acceptance(raw["scores"])["passed"]
