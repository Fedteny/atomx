"""Check the charge, coupling and experimental gates independently."""

import copy

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from atomx.properties.transitions import ionic_response as old
from atomx.properties.transitions import ionic_surface as ion
from docs.nist_poles import ba_score


@pytest.mark.parametrize("k", [-5, -1, 1, 4])
def test_evanescent_charge_and_log_derivative(k):
    t, r, z = -0.81, 40.0, 2
    assert ion.boundary(t, k, 0, r) == pytest.approx(old.flux(t, k, r), abs=1e-14)

    # Integrate the Dirac ratio cQ/P inward from a remote point. An
    # approximate far boundary is damped exponentially over 40 bohr.
    def derivative(x, y):
        v = t + z / x
        return 2 * k * y / x - v - (2 + v / ion.C_SQ) * y**2

    y0 = -np.sqrt(-t / (2 + t / ion.C_SQ))
    out = solve_ivp(derivative, [2 * r, r], [y0], rtol=1e-12, atol=1e-13)
    assert out.success
    assert abs(ion.boundary(t, k, z, r) + k / (2 * r) - out.y[0, -1]) < 1e-11
    with pytest.raises(ValueError):
        ion.boundary(0, k, z, r)


def test_coupled_direct_solve_open_closed_occupancy_and_sign():
    rng = np.random.default_rng(87)
    energies = np.array([-37000.0, -0.13, 0.38, 0.68, 2.0, 8.0])
    w = rng.normal(size=6) * 0.12
    v = np.linalg.qr(rng.normal(size=(9, 6)))[0]
    block = old.op.OpenBlock(2, 40.0, energies, v, w, 0.0, 0.0, 1e-12)
    src = rng.normal(size=(9, 3))
    u = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    # Second threshold coincides with a box root. One channel is closed.
    t = np.array([-0.7, 0.38, 0.38])
    raw = rng.normal(size=(3, 9, 9)) * 0.003
    changes = raw + raw.transpose(0, 2, 1)
    pairs = [(0, 0), (1, 2), (0, 1)]
    release = (u * t) @ u.T
    flux = (u * np.array([ion.boundary(x, 2, 2, 40.0) for x in t])) @ u.T
    matrix = (
        np.kron(np.eye(3), np.diag(energies))
        - np.kron(release, np.eye(6))
        - np.kron(flux, np.outer(w, w))
    )
    for i, (a, b) in enumerate(pairs):
        ix = slice(i * 6, (i + 1) * 6)
        matrix[ix, ix] += v.T @ (changes[a] + changes[b]) @ v
    rhs = (src.T @ v).ravel()
    raw = rhs @ np.linalg.solve(matrix, rhs)
    sea = np.sum(((v[:, 0] @ src) @ u) ** 2 / (energies[0] - t))
    ref = [raw.real - sea, 2 * raw.imag]
    for signs in [np.ones(3), np.array([1.0, -1.0, 1.0])]:
        z = u * signs[:, None]
        # A degenerate rotation cannot change the answer.
        z[:, 1:] = z[:, 1:] @ np.array([[0.6, 0.8], [-0.8, 0.6]])
        row = ion.response(block, t, z, src * signs, pairs, changes)
        np.testing.assert_allclose(row["actual"][:2], ref, atol=2e-8, rtol=1e-9)
        assert abs(row["common"][0] - ref[0]) > 1e-4
    with pytest.raises(ValueError):
        ion.response(block, t, u * 2, src, pairs, changes)


def snapshot():
    return ba_score.read(ba_score.ba.OUT)


def test_complete_projected_channels_and_controls():
    d = snapshot()
    result = ba_score.replay(d["cases"])
    assert result == d["report"]
    for grid, row in d["cases"].items():
        assert len(row["rows"]) == 152
        assert sum(v["count"] for v in row["rows"]) == 4646
        assert len(row["checks"]) == 9
        assert result["control_error_eV"][grid] < 0.001
    assert result["cases"]["actual"]["numerical_pass"]
    f = result["by_ell_eV"]
    assert f["M1"]["3"]["full"] < -14.0
    assert f["M3"]["3"]["common"] - f["L1"]["3"]["common"] < -0.79
    for key in ("L2M1", "L3M1"):
        e = result["errors_eV"]
        assert abs(e["actual"][key]) < min(
            abs(e[m][key]) for m in ("common", "free", "full")
        )
    changed = copy.deepcopy(d["cases"]["fine"])
    changed["rows"].pop()
    archive = ba_score.json.loads(
        ba_score.old.gzip.decompress(ba_score.old.ARCHIVE.read_bytes())
    )
    with pytest.raises(ValueError, match="missing angular"):
        ba_score.reduce_case(
            changed, ba_score.read(ba_score.ba.coupled.OUT), archive["Ba"]["fine"]
        )


@pytest.mark.xfail(strict=True, reason="Ba L1M2 and L1M3 still miss absolute energies")
def test_ba_beats_nist():
    scores = snapshot()["report"]["scores"]
    assert all(
        scores["actual"][k] < min(scores[m][k] for m in ("NIST", "free"))
        for k in ("mae_eV", "maximum_eV", "split_eV")
    )
