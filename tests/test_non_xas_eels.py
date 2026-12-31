"""Independent checks of the uniaxial bulk loss and the two EELS gates."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import lebedev_rule

from atomx.embedding.powder_loss import uniaxial_powder_loss
from docs.non_xas import eels


def test_uniaxial_limit_and_antiderivative():
    ab = np.array([1.2 + 0.1j, 0.9 + 0.2j, 3.0])
    c = np.array([0.75 + 0.4j, 1.7 + 0.5j, 2.0])
    np.testing.assert_allclose(uniaxial_powder_loss(ab, ab), -(1 / ab).imag)
    z = np.sqrt(c / ab - 1)
    analytic = -(np.arctan(z) / (ab * z)).imag
    np.testing.assert_allclose(
        uniaxial_powder_loss(ab, c), analytic, atol=2e-15, rtol=0
    )


def test_tilted_tensor_on_the_full_sphere():
    ab, c = 0.9 + 0.2j, 1.7 + 0.5j
    n = np.array([1, 2, 3]) / np.sqrt(14)
    tensor = ab * np.eye(3) + (c - ab) * np.outer(n, n)
    xyz, w = lebedev_rule(47)
    longitudinal = np.sum(xyz * (tensor @ xyz), axis=0)
    full_sphere = w @ (-1 / longitudinal).imag / (4 * np.pi)
    result = uniaxial_powder_loss([ab], [c])[0]
    assert result == pytest.approx(full_sphere, abs=2e-14)
    assert abs(result - np.trace(-np.linalg.inv(tensor)).imag / 3) > 1e-3


@pytest.mark.parametrize(
    "ab,c,order",
    [
        ([], [], 32),
        ([1], [2, 3], 32),
        ([[1]], [[1]], 32),
        ([np.nan], [2], 32),
        ([1], [2 - 0.01j], 32),
        ([1], [-2], 32),
        ([1j], [0], 32),
        ([1], [2], 1),
        ([1], [2], 2.5),
    ],
)
def test_refuse_invalid_or_singular_tensor(ab, c, order):
    with pytest.raises(ValueError):
        uniaxial_powder_loss(ab, c, order=order)


def test_energy_integration_resolves_knots(monkeypatch):
    monkeypatch.setattr(eels, "accepted", lambda loss, strength, order: strength)
    grid = np.array([0.75, 1.11, 1.75])
    response = np.array([0.0, 2.0, 0.0])
    # The right bin is a trapezoid on the descending leg of the triangle.
    right = 0.25 * 2 * (1.75 - 1.25) / (1.75 - 1.11)
    got = eels.channels(grid, response, np.array([1.0, 1.5]))
    np.testing.assert_allclose(got, [1 - right, right], atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="unsupported"):
        eels.channels(grid, response, np.array([1.5, 2.0]))


def test_lorentz_midpoint_tail_masses_across_blocks():
    centers = np.full(33, 2.0)
    strength = np.arange(1, 34, dtype=float)
    edges = np.array([1.5, 2.0, 2.5])
    y, tails = eels.lorentz_bins(edges, centers, strength, 1)
    np.testing.assert_allclose(np.r_[y, tails], strength.sum() / 4)
    with pytest.raises(ValueError):
        eels.lorentz_bins(edges, centers, strength, 0)
    centers[0] = np.inf
    with pytest.raises(ValueError):
        eels.lorentz_bins(edges, centers, strength, 1)


def test_area_error_and_signed_cross_term():
    x = np.arange(4)
    y = np.array([1, 1, 3, 5])
    z = np.array([3, 3, 2, 1])
    result = eels.residual_parts(y, z, x < 2)
    terms = result["terms"]
    assert terms["cross"] < 0
    expected = eels.old.score(x, y, {"trial": z}, (0, 3))
    assert sum(terms.values()) == pytest.approx(expected["trial"]["R"])
    with pytest.raises(ValueError):
        eels.residual_parts(y, z, x < 0)


def test_peak_spacing_requires_two_local_maxima():
    x = np.arange(185, 211)
    y = np.maximum(20 - abs(x - 195), 20 - abs(x - 208))
    assert eels.peaks(x, y) == {"maxima_eV": [195, 206], "spacing_eV": None}
    y[x == 202] = 30
    assert eels.peaks(x, y)["spacing_eV"] == 7


def archive():
    return json.loads(Path(eels.__file__).with_suffix(".json").read_text())


def test_archived_identities_and_gates():
    record = archive()
    old = json.loads(eels.ARCHIVE.read_text())
    for file in (Path(eels.__file__), Path(eels.powder_loss.__file__), eels.ARCHIVE):
        eels.identity(file, record["sources"][file.name])
    assert record["experiment_sha256"] == {
        str(k): v for k, v in eels.old.DIGEST.items()
    }
    cu = record["cu"]
    assert cu["scores"]["all"]["gaussian"] == pytest.approx(
        old["cu"]["scores"]["measured"]
    )
    for name, parts in cu["residual_parts"].items():
        assert sum(parts["terms"].values()) == pytest.approx(
            cu["scores"]["all"][name]["R"]
        )
    assert cu["passed"] == all(
        eels.improves(row["lorentz"], row["gaussian"]) for row in cu["scores"].values()
    )
    for mesh, data in record["hbn"].items():
        manifest = json.dumps(data["files"], sort_keys=True).encode()
        assert hashlib.sha256(manifest).hexdigest() == eels.BN_MANIFESTS[int(mesh)]
        singlet = data["models"]["singlet"]
        assert data["paired"] == all(
            eels.improves(singlet["scores"]["longitudinal"], model["scores"]["origin"])
            for model in data["models"].values()
        )
        for model in data["models"].values():
            assert model["max_axis_error"] < 1e-10
            assert model["refinement_L1"] < 1e-5
        if mesh in ("4", "5"):
            assert singlet["peaks"]["longitudinal"] == data["observed_peaks"]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Cu Lorentz full-window R rises"
)
def test_archived_cu_experimental_gate():
    assert archive()["cu"]["passed"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="hBN singlet loses to IP on both finer meshes",
)
def test_archived_hbn_experimental_gate():
    assert archive()["hbn_passed"]
