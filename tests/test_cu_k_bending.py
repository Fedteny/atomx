"""Cu bending diagnostics. The independent small matrix includes path reversals."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import cu_k_bending as bend

FOLDER = Path(__file__).resolve().parents[1] / "docs/spectra_tier2/bending"


def test_counts_and_conditioning():
    np.testing.assert_array_equal(bend.multiplicities(), [12] * 4 + [6] * 4)
    assert bend.R > bend.DIAMETER
    for t in (11, 293):
        v, d2 = bend.thermal(t)
        d1 = bend.debye.correlated_debye_msrd(bend.R, temperature_K=t)
        cov = np.array([[d1, d2 / 2], [d2 / 2, d2]])
        assert v == pytest.approx(1 / np.linalg.inv(cov)[0, 0], abs=1e-14)


def matrix_power(pts, d, p, decay, legs):
    """Sum all returns of a given order on the chosen sites without a path list."""
    n = 9
    i, j = np.where(~np.eye(len(pts), dtype=bool))
    vec = pts[i] - pts[j]
    block = next(bend.real_space._translation_blocks(vec, [p], 2))
    # At order four, a direct 2R leg would exceed the frozen equilibrium
    # perimeter 4R. At order three it belongs to the two allowed triangles.
    if legs == 4:
        block[np.abs(vec[:, 2]) > bend.R] = 0
    u = np.zeros((len(pts), n, len(pts), n), complex)
    u[i, :, j, :] = block * np.exp(-decay * np.linalg.norm(vec, axis=1))[:, None, None]
    u = u.reshape(len(pts) * n, -1)
    t = np.expm1(2j * np.repeat(d, [1, 3, 5], axis=1).ravel()) / 2
    g = np.linalg.matrix_power(u * t, legs - 1) @ u
    return np.exp(2j * d[0, 1]) * np.trace(g[1:4, 1:4]) / 3


@pytest.mark.parametrize("start", [0, 1])
def test_all_three_site_returns_by_inclusion_exclusion(start):
    p = np.array([4.2])
    decay = np.array([0.17])
    d = np.array([[[0.14, 0.34, 0.31], [0.22, 0.21, 0.43], [0.32, 0.42, 0.17]]])
    x = 0.13
    a = bend.waves([x], p, d, decay)[0, :, 0]
    pts = np.array([[0.0, 0.0, 0.0], [x, 0.0, bend.R], [0.0, 0.0, 2 * bend.R]])
    order = [start, 1 - start, 2]
    phases = d[0, np.abs(np.array(order) - start)]
    pts = pts[order]
    for legs in (3, 4):
        values = [
            matrix_power(pts[ix], phases[ix], p[0], decay[0], legs)
            for ix in ([0, 1, 2], [0, 1], [0, 2])
        ]
        want = values[0] - values[1] - values[2]
        have = sum(
            v
            for path, v in zip(bend.PATHS, a, strict=True)
            if path[0] == start and len(path) == legs
        )
        np.testing.assert_allclose(have, want, atol=1e-14, rtol=0)


def test_overlapping_spheres_rejected(monkeypatch):
    monkeypatch.setattr(bend, "DIAMETER", bend.R + 0.01)
    with pytest.raises(ValueError, match="overlapping"):
        bend.waves([0], np.array([4.0]), np.zeros((1, 3, 3)), np.zeros(1))


def test_single_replacement_and_scoring():
    report = json.loads((FOLDER / "report.json").read_text())
    table = FOLDER / "prediction.csv"
    assert bend.foil.sha256(table) == report["sha256"][table.name]
    x = np.loadtxt(table, delimiter=",", skiprows=1).reshape(10, 61, 21)
    base, feff = bend.baseline()
    np.testing.assert_array_equal(x[:, :, 2], base)
    delta = (x[:, :, 13:] - x[:, :, 5:13]).transpose(0, 2, 1)
    np.testing.assert_array_equal(delta[:, 0], 0.0)
    np.testing.assert_allclose(
        x[:, :, 3], base + delta[:, 1:4].sum(1), atol=1e-15, rtol=0
    )
    np.testing.assert_allclose(
        x[:, :, 4], base + delta[:, 1:].sum(1), atol=1e-15, rtol=0
    )
    if bend.foil.ARCHIVE.exists():
        y = bend.series.targets(bend.foil.ARCHIVE)
        for i, t in enumerate(bend.series.T):
            result = bend.compare(base[i], feff[i], delta[i], y[i])
            for win in ("full", "high"):
                for key in result[win]:
                    a = result[win][key]
                    b = report["scores"][str(t)][win][key]
                    for name in a:
                        np.testing.assert_allclose(a[name], b[name], atol=1e-13, rtol=0)


def test_live_correction_uses_only_electronic_input(monkeypatch, tmp_path):
    if not bend.ARCHIVE.exists():
        pytest.skip("local electronic archive absent")
    # The production-style call must not load either frozen predictions or targets.
    monkeypatch.setattr(bend, "BASE", tmp_path / "missing.csv")
    monkeypatch.setattr(bend, "FOCUS", tmp_path / "missing.json")
    args = tuple(row[::30] for row in bend.source(bend.ARCHIVE))
    data = np.loadtxt(FOLDER / "prediction.csv", delimiter=",", skiprows=1)
    for temp in (11, 293):
        rows = data[data[:, 0] == temp][::30]
        change = bend.correction(temp, *args)
        np.testing.assert_allclose(rows[:, 2] + change, rows[:, 4], rtol=0, atol=1e-13)


@pytest.mark.parametrize("lmax", [1, 4, 12])
def test_local_frames_match_every_complex_return_and_rotation(lmax):
    # Keep high partial waves deliberately large. Use kR > 2*lmax to
    # exercise their interference without evanescent ill-conditioning.
    rng = np.random.default_rng(62517)
    d = rng.uniform(-0.4, 0.4, (3, 3, lmax + 1))
    p = np.array([10.5, 12.0, 13.5])
    decay = np.array([0.0, 0.21, 0.035])
    x = np.array([0.0, 0.12, -0.12, 0.85, 0.0])
    rot = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    args = (x, p, d, decay)
    exact = bend._cartesian_waves(*args)
    tilted = bend.waves(*args, rotation=rot)
    result = bend.waves(*args)
    assert result.shape == (len(x), len(bend.PATHS), len(p))
    assert result.dtype == np.complex128
    for ref in (exact, tilted):
        np.testing.assert_allclose(result, ref, rtol=0, atol=2e-13)
    np.testing.assert_allclose(result[1], result[2], rtol=0, atol=2e-13)
    np.testing.assert_allclose(result[0], result[-1], rtol=0, atol=2e-13)
    np.testing.assert_allclose(
        result[:, [1, 4, 6]], exact[:, [2, 5, 7]], rtol=0, atol=2e-13
    )
    assert np.max(np.abs(result.imag)) > 1e-5
    if lmax > 1:
        smaller = bend.waves(x, p, d[:, :, :-1], decay)
        assert np.max(abs(result - smaller)) > 1e-6


def test_midpoint_revisit_uses_the_absorber_again():
    p = np.array([4.2])
    decay = np.array([0.17])
    d = np.array([[[0.14, 0.34, 0.31], [0.22, 0.21, 0.43], [0.32, 0.42, 0.17]]])
    original = bend.waves([0.32], p, d, decay)
    # Keep the initial P-phase and change only re-scattering in the D channel.
    d[0, 0, 2] *= -1
    changed = bend.waves([0.32], p, d, decay)
    np.testing.assert_array_equal(changed[:, :6], original[:, :6])
    assert np.min(abs(changed[:, 6:] - original[:, 6:])) > 1e-7
    np.testing.assert_allclose(
        changed, bend._cartesian_waves([0.32], p, d, decay), rtol=0, atol=2e-14
    )


def test_no_p_channel_rejected():
    with pytest.raises(ValueError, match="p-channel"):
        bend.waves([0.0], np.array([4.0]), np.zeros((1, 3, 1)), np.zeros(1))
