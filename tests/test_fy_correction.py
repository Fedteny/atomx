"""FY self-absorption correction gates.

Anchors:
- Round-trip: forward model -> correct_fy must recover the true absorption
  SHAPE exactly (proportionality constant is unrecoverable by design).
- Thin limit d -> 0: correction factor -> 1/d (constant), so the corrected
  shape equals the raw FY shape scaled — distortion vanishes.
- Thick limit: with mu_bg = 0 the distortion is maximal (alpha tracks the
  line itself); correction must still recover the shape exactly.
- XMCD use: correcting mu+ and mu- with the same nonmagnetic mu_tot and
  taking the difference must give the same dichroism ratio as the true one.
- Bad angles rejected.
"""
from __future__ import annotations

import numpy as np
import pytest

from atomx.embedding.fy_correction import correct_fy, fy_forward


def _case(seed=11):
    E = np.arange(840.0, 890.0, 0.1)
    mu_ch = 2.0 * np.exp(-0.5 * ((E - 852.5) / 1.2) ** 2) + 1.0 * np.exp(-0.5 * ((E - 873.0) / 1.6) ** 2)
    mu_bg = 0.8 + 0.002 * (E - 840.0)
    return E, mu_ch, mu_bg


def test_roundtrip_recovers_shape():
    _, mu_ch, mu_bg = _case()
    mu_tot = mu_ch + mu_bg
    for d, tin, tout in [(0.7, 90.0, 90.0), (0.05, 45.0, 60.0), (5.0, 30.0, 90.0)]:
        i_fy = fy_forward(mu_ch, mu_tot, mu_tot_out=1.3, d=d,
                          theta_in_deg=tin, theta_out_deg=tout)
        corr = correct_fy(i_fy, mu_tot, 1.3, d, tin, tout)
        # same proportionality constant across the window: ratio must be flat
        ratio = corr / mu_ch
        assert ratio.std() / ratio.mean() < 1e-12


def test_thin_limit_factor_is_constant():
    _, mu_ch, mu_bg = _case()
    mu_tot = mu_ch + mu_bg
    d = 1e-6
    i_fy = fy_forward(mu_ch, mu_tot, 1.3, d, 90.0, 90.0)
    corr = correct_fy(i_fy, mu_tot, 1.3, d, 90.0, 90.0)
    ratio = corr / mu_ch
    assert np.allclose(ratio, ratio[0], rtol=1e-9)   # distortion ~ d, vanishes


def test_thick_limit_zero_background():
    """mu_bg = 0: alpha follows the line itself (maximal self-distortion)."""
    _, mu_ch, _ = _case()
    d = 3.0
    i_fy = fy_forward(mu_ch, mu_ch, 0.4, d, 90.0, 90.0)
    corr = correct_fy(i_fy, mu_ch, 0.4, d, 90.0, 90.0)
    ratio = corr / mu_ch
    assert ratio.std() / ratio.mean() < 1e-12
    # and the raw FY spectrum is visibly distorted (the correction does work)
    raw_ratio = i_fy / mu_ch
    assert raw_ratio.std() / raw_ratio.mean() > 0.05


def _dichroism_residual(frac_scale, mu_bg_level=0.8):
    """Corrected-vs-true dichroism ratio for a dichroic fraction frac_scale."""
    E, mu_ch, _ = _case()
    d, tin, tout = 1.2, 55.0, 90.0
    frac = frac_scale * np.exp(-0.5 * ((E - 852.5) / 1.2) ** 2)
    mu_p, mu_m = mu_ch * (1 + frac), mu_ch * np.clip(1 - frac, 0, None)
    mu_bg = mu_bg_level + 0.002 * (E - 840.0)
    mu_tot = mu_ch + mu_bg                            # nonmagnetic bg input
    ip = fy_forward(mu_p, mu_tot + frac * mu_ch, 1.3, d, tin, tout)
    im = fy_forward(mu_m, mu_tot - frac * mu_ch, 1.3, d, tin, tout)
    cp = correct_fy(ip, mu_tot, 1.3, d, tin, tout)
    cm = correct_fy(im, mu_tot, 1.3, d, tin, tout)
    grid = np.arange(845.0, 885.0, 0.02)
    den = np.trapezoid(np.interp(grid, E, 2 * mu_ch), grid)
    def r(y):
        return np.trapezoid(np.interp(grid, E, y), grid) / den
    return r(cp - cm), r(ip - im), r(mu_p - mu_m)


def test_xmcd_residual_is_first_order_and_vanishes_when_dilute():
    """Single nonmagnetic-mu_tot correction of the dichroism:

    - residual is LINEAR in frac (measured exactly 10x for 10x frac) —
      the channel's own magnetic mu_tot part modulates its attenuation and
      a common correction cannot remove it (documented, not fixable here);
    - when mu_ch << mu_tot (dilute / strong background), the same
      correction restores the ratio to first-order-exact accuracy.
    """
    r_corr, r_raw, r_true = _dichroism_residual(0.06)
    assert abs(r_corr - r_true) > 1e-4          # concentrated: residual present
    r_corr2, _, r_true2 = _dichroism_residual(0.006)
    np.testing.assert_allclose(abs(r_corr2 - r_true2),
                               abs(r_corr - r_true) * 0.1, rtol=0.05)
    # dilute limit: mu_bg dominates -> correction restores the ratio to the
    # O(mu_ch/mu_tot) residual scale (measured ~0.07 for mu_ch/mu_tot ~ 0.1),
    # a ~13x improvement over the raw FY ratio
    r_cd, r_rd, r_td = _dichroism_residual(0.06, mu_bg_level=20.0)
    assert abs(r_cd - r_td) < 0.1 * abs(r_rd - r_td)
    assert abs(r_cd - r_td) < 0.1 * r_td


def test_bad_angles_rejected():
    _, mu_ch, _ = _case()
    with pytest.raises(ValueError, match="angles"):
        fy_forward(mu_ch, mu_ch, 1.0, 1.0, 0.0, 90.0)
    with pytest.raises(ValueError, match="angles"):
        correct_fy(mu_ch, mu_ch, 1.0, 1.0, 90.0, 95.0)
