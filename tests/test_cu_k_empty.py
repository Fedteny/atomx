"""Independent checks of the fixed Cu optical window and symmetry reduction."""

import itertools

import numpy as np
import pytest

from scripts import cu_k_empty as empty


def test_coverage_minimum_over_k_with_fermi_reference():
    energy = np.array([[0.1, 6.1, 6.25], [0.2, 7.1, 8.25]])
    assert not empty.coverage(energy, 0.25, 2)["covers_6Ha"]
    assert empty.coverage(energy, 0.25, 3) == {
        "min_Emax_Ha": 6,
        "max_Emax_Ha": 8,
        "covers_6Ha": True,
    }


def test_cubic_folding_uses_first_matching_operation(tmp_path, monkeypatch):
    monkeypatch.setattr(empty, "N_MESH", 2)
    primitive = (np.ones((3, 3)) - np.eye(3)) / 2
    # Try the three cyclic permutations first. They rotate each of the
    # three X points to the representative. Gamma matches identity first.
    perms = sorted(itertools.permutations(range(3)), key=lambda p: (p[1] - p[0]) % 3)
    with (tmp_path / "SYMCRYS.OUT").open("w") as stream:
        for perm in perms:
            for signs in itertools.product([1, -1], repeat=3):
                rotation = np.eye(3)[list(perm)] * signs
                lattice = np.linalg.solve(primitive, rotation @ primitive)
                stream.write(" spatial rotation :\n")
                np.savetxt(stream, np.rint(lattice), fmt="%d")
    grid = np.zeros((3, 8))
    grid[:, 1:4] = [[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]]
    grid[:, 7] = np.array([1, 4, 3]) / 8
    w = empty.weights_33(tmp_path, grid)
    np.testing.assert_array_equal(w * 8, [[0, 0, 1], [0, 0, 4], [1, 1, 1]])


@pytest.mark.parametrize("cap", [2, 3])
def test_drude_plus_resonant_and_antiresonant_poles(cap):
    e = np.array([[-0.005, 0.01, 0.89]])
    f = np.array([[1.6, 0.3, 0]])
    p = np.zeros((1, 3, 3, 3), complex)
    p[0, 0, 0] = [2, 3, 1]
    p[0, 0, 1] = [2j, 1, 1 + 2j]
    p[0, 0, 2] = [1, 2, 0.5j]
    p[0, 1:, 0] = p[0, 0, 1:].conj()
    w = np.array([[0.25, 0.0, 0.75]])
    eps, wp = empty.dielectric(e, f, 0, p, w, cap)
    pref = 4 * np.pi / (empty.A**3 / 4)
    drude = pref * 2 * 1.75 * np.exp(-0.25) / (0.01 * np.sqrt(np.pi))
    assert wp == pytest.approx(np.sqrt(drude), rel=1e-14)
    z = empty.W + 1j * float(np.float32(0.01))
    ref = 1 - drude / z**2
    for gap, strength in [(0.015, 4.75 * 0.85), (0.895, 0.4375)][: cap - 1]:
        ref -= pref * 1.6 * strength / gap / z * (1 / (z - gap) + 1 / (z + gap))
    np.testing.assert_allclose(eps, ref, rtol=2e-13, atol=1e-12)
    with pytest.raises(ValueError, match="occupied"):
        empty.dielectric(e, f, 0, p, w, 1)
