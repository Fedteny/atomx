#!/usr/bin/env python3
"""Tests for the dynamic-screening (shake-up sideband) module."""
from __future__ import annotations

import math

import numpy as np
import pytest

from atomx.embedding.dynamic_screening import (
    screening_strength,
    shake_convolve,
    sideband_weights,
)


class TestScreeningStrength:
    def test_ln_rule(self):
        # eps_0/eps_inf = e -> S = 1/2
        assert screening_strength(2.0 * math.e, 2.0) == pytest.approx(0.5)

    def test_ordering(self):
        assert screening_strength(10.0, 5.5) > 0.0
        with pytest.raises(ValueError):
            screening_strength(5.5, 10.0)
        with pytest.raises(ValueError):
            screening_strength(10.0, 1.0)


class TestSidebandWeights:
    def test_sum_rule(self):
        for S in (0.01, 0.1, 0.3, 1.0, 3.0):
            p = sideband_weights(S)
            assert p.sum() == pytest.approx(1.0, abs=1e-8)
            assert p[0] == pytest.approx(math.exp(-S), rel=1e-6)  # Z
            assert np.all(p >= 0.0)

    def test_poisson_recursion(self):
        S = 0.4
        p = sideband_weights(S, n_max=6)
        for n in range(6):
            assert p[n + 1] == pytest.approx(p[n] * S / (n + 1), rel=1e-9)

    def test_zero_coupling(self):
        p = sideband_weights(0.0)
        assert p[0] == pytest.approx(1.0)
        assert p[1:] == pytest.approx(np.zeros(len(p) - 1))


class TestShakeConvolve:
    om = np.arange(-30.0, 60.0, 0.05)

    def gauss(self, x0, w):
        return np.exp(-((self.om - x0) / w) ** 2)

    def test_sum_rule_area(self):
        mu = self.gauss(0.0, 2.0) + 0.5 * self.gauss(20.0, 3.0)
        out = shake_convolve(self.om, mu, S=0.5, omega_b_eV=7.0)
        # grid is wide enough that all replica mass stays interior
        assert np.trapezoid(out, self.om) == pytest.approx(np.trapezoid(mu, self.om), rel=1e-3)

    def test_main_line_weight(self):
        mu = self.gauss(0.0, 1.5)
        out = shake_convolve(self.om, mu, S=math.log(2.0), omega_b_eV=8.0)
        peak_region = np.abs(self.om) < 3.0
        # Z = 1/2 of the area must remain within +-3 eV of the main line
        assert np.trapezoid(out[peak_region], self.om[peak_region]) == \
            pytest.approx(0.5 * np.trapezoid(mu, self.om), rel=0.02)

    def test_satellite_position(self):
        mu = self.gauss(0.0, 1.0)
        out = shake_convolve(self.om, mu, S=1.0, omega_b_eV=6.0)
        for n in (1, 2):
            m = (self.om > n * 6.0 - 2.0) & (self.om < n * 6.0 + 2.0)
            expected = math.exp(-1.0) / math.factorial(n)
            assert np.trapezoid(out[m], self.om[m]) == pytest.approx(
                expected * np.trapezoid(mu, self.om), rel=0.05)

    def test_zero_coupling_identity(self):
        mu = self.gauss(1.0, 2.0)
        out = shake_convolve(self.om, mu, S=0.0, omega_b_eV=5.0)
        assert out == pytest.approx(mu, abs=1e-10)

    def test_validation(self):
        with pytest.raises(ValueError):
            shake_convolve(self.om, np.ones_like(self.om), S=0.5, omega_b_eV=0.0)
