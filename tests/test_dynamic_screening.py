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


class TestStickComb:
    om = np.arange(-30.0, 60.0, 0.02)

    def test_area_and_positions(self):
        from atomx.embedding.dynamic_screening import stick_comb_spectrum
        sp = stick_comb_spectrum(self.om, np.array([0.0, 20.0]), np.array([1.0, 0.5]),
                                 np.array([0.4, 0.4]), omega_b_eV=6.0,
                                 gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=15.0)
        assert np.trapezoid(sp, self.om) == pytest.approx(1.5, rel=0.01)
        main = np.abs(self.om) < 2.0
        # Z = e^-0.4 of line 1 area stays at 0
        assert np.trapezoid(sp[main], self.om[main]) == pytest.approx(
            math.exp(-0.4) * 1.0, rel=0.05)

    def test_state_dependent_splitting(self):
        from atomx.embedding.dynamic_screening import stick_comb_spectrum
        # line with S=0 has no replica; line with S=0.8 does
        sp = stick_comb_spectrum(self.om, np.array([0.0, 1.0]), np.array([1.0, 1.0]),
                                 np.array([0.0, 0.8]), omega_b_eV=8.0,
                                 gamma_l3_eV=0.3, gamma_l2_eV=0.3, l3_l2_split_eV=30.0)
        assert np.trapezoid(sp, self.om) == pytest.approx(2.0, rel=0.01)
        m8 = np.abs(self.om - 9.0) < 3.0
        assert np.trapezoid(sp[m8], self.om[m8]) == pytest.approx(
            math.exp(-0.8) * 0.8, rel=0.08)


class TestNormalizeCoupling:
    def test_budget_preserved(self):
        from atomx.embedding.resolved_l23 import normalize_coupling
        o = np.array([1.0, 2.0, 4.0, 8.0])
        a = np.array([4.0, 3.0, 2.0, 1.0])
        s = normalize_coupling(0.6, o, a)
        assert float(np.sum(a * s) / np.sum(a)) == pytest.approx(0.6, rel=1e-9)
        assert np.all(s >= 0.0)

    def test_zero_coupling_rejected(self):
        from atomx.embedding.resolved_l23 import normalize_coupling
        with pytest.raises(ValueError):
            normalize_coupling(0.5, np.zeros(2), np.array([1.0, 1.0]))


class TestL23Sticks:
    def _blocks(self):
        import atomx.embedding.charge_transfer_multiplet as ai
        from atomx.embedding.resolved_l23 import l23_sticks
        h = ai.cubic_crystal_field(0.8)
        pd = {"F0pd": 6.0, "F2pd": 3.0, "G1pd": 2.0, "G3pd": 0.6}
        ini = ai.BlockParameters(h_d=h, F0dd=0.0, F2dd=9.0, F4dd=5.6, zeta_d=0.0)
        fin = ai.BlockParameters(h_d=h, F0dd=0.0, F2dd=9.0, F4dd=5.6, zeta_d=0.0,
                                 eps_p=-50.0, zeta_p=8.0, pd=pd)
        return ai, ini, fin, l23_sticks

    def test_matches_lanczos_spectrum(self):
        ai, ini, fin, l23_sticks = self._blocks()
        om = np.arange(-20.0, 45.0, 0.05)
        ref = ai.l23_spectrum(8, ini, fin, with_ligands=False, omega_eV=om,
                              gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=12.0).spectrum
        st = l23_sticks(8, ini, fin)
        from atomx.embedding.dynamic_screening import stick_comb_spectrum
        mine = stick_comb_spectrum(om, st.energy_eV, st.intensity,
                                   np.zeros_like(st.energy_eV), omega_b_eV=5.0,
                                   gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=12.0)
        a_ref = np.trapezoid(ref, om)
        a_mine = np.trapezoid(mine, om)
        assert a_mine == pytest.approx(a_ref, rel=0.01)
        assert np.corrcoef(ref, mine)[0, 1] > 0.999

    def test_hole_coupling_positive_and_scaled(self):
        ai, ini, fin, l23_sticks = self._blocks()
        st = l23_sticks(8, ini, fin)
        bright = st.intensity > 1e-6
        assert np.all(st.hole_coupling_eV[bright] > 0.0)
        # o = <dH/dx> is linear in the reference pd: doubling pd doubles the
        # hole-potential expectation (linearity of H in pd)
        st2 = l23_sticks(8, ini, fin.__class__(**{**fin.__dict__, "pd": {k: 2.0 * v for k, v in fin.pd.items()}}))
        # (3e-3: degenerate-manifold mixing limits finite-difference exactness to ~1e-3)
        assert np.allclose(st2.hole_coupling_eV, 2.0 * st.hole_coupling_eV, rtol=3e-3)
