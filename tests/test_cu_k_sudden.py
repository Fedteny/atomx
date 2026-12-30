"""Atom-only controls and replay of Cu K no-shake diagnostics."""

import json

import numpy as np
import pytest

from scripts import cu_k_sudden as sudden


def identity(valence=True):
    return {
        k: np.eye(len(v) + int(k == -1 and valence), dtype=complex)
        for k, v in sudden.SHELLS.items()
    }


@pytest.mark.parametrize("valence", [True, False])
def test_unrelaxed_limit_and_filled_shell_rotations(valence):
    tables = identity(valence)
    # Complex basis change within each filled pair, independently in each kappa.
    u = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    tables[1] = u
    tables[-2] = u.conj()
    tables[-1][1:3, 1:3] = u
    result = sudden.project(dict(reversed(list(tables.items()))), valence)
    assert result["P"] == pytest.approx(1)
    assert result["N"] == 27 + valence
    assert result["diagonal_only"] < 0.01
    np.testing.assert_allclose(
        result["probabilities"], np.eye(4 if valence else 2), atol=1e-13
    )


def test_full_d_shell_multiplicity_and_surviving_1s():
    tables = identity()
    tables[2][0, 0] = 0.8j
    tables[-3][0, 0] = 0.7
    tables[-1][0, 0] = -0.81
    assert sudden.project(tables, True)["P"] == pytest.approx(
        0.8**8 * 0.7**12 * 0.81**2
    )


def test_sum_opposite_magnetic_daughters():
    tables = identity()
    # Rotation between singly occupied shells. Opposite m sectors allow
    # two assignments of the final orbitals, giving c^4 + s^4.
    c, s = 0.6, 0.8
    tables[-1][np.ix_([0, 3], [0, 3])] = [[c, 1j * s], [1j * s, c]]
    x = sudden.project(tables, True)
    assert x["P"] == pytest.approx((1 + c**4 + s**4) / 2)
    assert x["probabilities"][1][2] == pytest.approx(s**4)
    tables[-1][:, 0] *= np.exp(1.234j)
    tables[-1][3, :] *= np.exp(0.456j)
    assert sudden.project(tables, True)["P"] == pytest.approx(x["P"])


def test_missing_or_noncontractive_overlap():
    with pytest.raises(ValueError, match="complete"):
        sudden.project({}, True)
    with pytest.raises(ValueError, match="missing"):
        sudden.project(identity(False), True)
    tables = identity()
    tables[2][0, 0] = 1.0001
    with pytest.raises(ValueError, match="contractive"):
        sudden.project(tables, True)


def test_radial_and_experimental_replay():
    report = json.loads((sudden.HERE / "report.json").read_text())
    data = sudden.summary(sudden.HERE)
    for label in ("neutral", "ion"):
        pair = data[label]
        assert pair["stable"]
        for n in ("100", "140"):
            assert pair[n]["snapshot"] == report["pairs"][label][n]["snapshot"]
            assert pair[n]["P"] == pytest.approx(
                report["pairs"][label][n]["P"], abs=1e-12, rel=0
            )
        p = pair["140"]["P"]
        for scores in report["scores"].values():
            for engine in ("atomx", "feff"):
                old = scores[engine]
                new = scores[label if engine == "atomx" else label + "_feff"]
                assert new["pearson_r"] == pytest.approx(
                    old["pearson_r"], abs=1e-12, rel=0
                )
                for prefix in ("", "high_"):
                    a = old[prefix + "amplitude"]
                    assert new[prefix + "amplitude"] == pytest.approx(
                        p * a, abs=1e-12, rel=0
                    )
                    r = 1 + p * (old[prefix + "R"] - 1) + p * (p - 1) * a * a
                    assert new[prefix + "R"] == pytest.approx(r, abs=1e-12, rel=0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Neutral Cu sudden projection worsens 3–9 Å⁻¹ cooling R, 0.213213→0.217514",
)
def test_cooling_full_window():
    report = json.loads((sudden.HERE / "report.json").read_text())
    row = report["scores"]["cooling"]
    assert row["neutral"]["R"] <= row["atomx"]["R"]
