"""Independent single-return and signed exchange attribution controls."""

import numpy as np
import pytest

from atomx.scattering.real_space import k_edge_chi
from scripts.cu_k_exchange_diagnosis import (
    polar_components,
    shell_return,
    signed_R,
    site_components,
)


@pytest.mark.parametrize("ell", range(5))
def test_complex_oriented_pair(ell):
    # Resolve real and imaginary parts with two independent central p phases.
    k = np.array([1.5, 2.6, 4.1])
    xyz = [[0.0, 0.0, 0.0], [1.0, -2.0, 2.0]]
    d = np.zeros((len(k), 2, 5))
    d[:, 1, ell] = [0.21, -0.17, 0.45]
    real = k_edge_chi(xyz, k, d).single
    d[:, 0, 1] = -np.pi / 4
    imag = k_edge_chi(xyz, k, d).single
    expected = shell_return(3 * k, d[:, 1], 1)
    np.testing.assert_allclose(real + 1j * imag, expected[:, ell], atol=1e-12, rtol=0)


def test_symmetric_projection_preserves_cross_channel_phases():
    z = np.array([[1 + 2j, 0.2 - 0.3j], [0.1 + 1j, 2.0 - 1.3j]])
    purely_scaled, rotation = polar_components(z, 2 * z)
    np.testing.assert_allclose(purely_scaled.sum(axis=1), z.sum(axis=1))
    np.testing.assert_allclose(rotation.sum(axis=1), 0, atol=1e-14)
    scaled, rotation = polar_components(z, -1j * z)
    np.testing.assert_allclose(scaled.sum(axis=1), 0, atol=1e-14)
    np.testing.assert_allclose(rotation.sum(axis=1), (-1 - 1j) * z.sum(axis=1))
    with pytest.raises(ValueError, match="antipodal"):
        polar_components(z, -z)
    with pytest.raises(ValueError, match="vanishing"):
        polar_components(z, np.array([[1, -1], [1, 1]]))


def test_site_attribution_and_signed_residual():
    k = np.arange(3.0, 7.0)
    target = k.copy()
    rows = {"LL": k + 1, "FL": k - 3, "LF": 2 - k, "FF": k * 3.0}
    comp = site_components(rows)
    np.testing.assert_allclose(
        comp["center"], (rows["FL"] - rows["LL"] + rows["FF"] - rows["LF"]) / 2
    )
    attribution = sum(
        signed_R(k, rows["LL"], rows["FF"], comp[name], target)
        for name in ("center", "shell")
    )
    expected = np.sum(
        (k**2 * rows["FF"] - target) ** 2 - (k**2 * rows["LL"] - target) ** 2
    ) / np.sum(target**2)
    np.testing.assert_allclose(attribution, expected)
