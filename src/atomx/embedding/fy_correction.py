"""Fluorescence-yield (FY) self-absorption distortion correction.

Measured FY spectra are NOT proportional to the absorption cross section:
emitted photons are reabsorbed on the way out and the incident beam is
attenuated on the way in.  For a uniform slab (single emitting element,
thickness d, incident angle theta_in and exit angle theta_out measured
from the SURFACE), the exact layer integral gives

    I_FY(ω) = C · μ_ch(ω) · [1 − exp(−α(ω) d)] / α(ω)
    α(ω)     = μ_tot(ω)/sinθ_in + μ_tot(ω_out)/sinθ_out

with μ_tot = μ_ch + μ_bg the total linear absorption coefficient at the
incident energy and μ_tot(ω_out) at the (fixed) emitted line.  The
correction inverts this exactly given μ_tot:

    I_corr(ω) = I_FY(ω) · α(ω) / [1 − exp(−α(ω) d)]

Declarations and limits (no silent fallbacks):
- μ_tot(ω) is a REQUIRED caller input (measured TEY, XCOM/Chantler tables,
  or atomx atomic_sigma_pi).  Guessing it from the FY spectrum itself is
  not offered: that inversion is underdetermined without an edge-jump
  constraint and would smuggle in the distortion it tries to remove.
- μ_bg is assumed nonmagnetic: the same μ_tot corrects μ+ and μ−.  The
  residual is FIRST order in the channel's magnetic μ_tot part, of relative
  size ~ μ_ch·|∂ ln att/∂μ_tot| (att = the slab factor): the dichroism of
  the total absorption modulates each channel's own attenuation, and a
  single-μ_tot correction cannot know it.  The residual vanishes in the
  thin limit (μ_ch d ≪ 1) and when μ_ch ≪ μ_tot (dilute/strong-background
  samples).  For thick concentrated magnetic samples, correct each channel
  with its own iterated μ_tot±(ω) (call correct_fy per channel) — the
  module deliberately does not guess μ_ch from the FY spectrum itself.
- The slab is uniform; pinholes and surface roughness are outside the model.
- theta_in = theta_out = 90° (normal incidence / surface exit... i.e. the
  angles convention) must be given explicitly; the model takes sine ratios,
  so 90° means grazing-free geometry.
"""
from __future__ import annotations

import numpy as np


def fy_forward(mu_ch: np.ndarray, mu_tot: np.ndarray, mu_tot_out: float, d: float,
               theta_in_deg: float, theta_out_deg: float) -> np.ndarray:
    """Forward model: FY intensity from the true absorption shape.

    ``mu_ch``: resonant-channel absorption coefficient grid (a.u.).
    ``mu_tot``: total coefficient at the incident energies, mu_ch + mu_bg
    (same units; the background does not emit).
    ``mu_tot_out``: total coefficient at the emitted photon energy.
    ``d``: slab thickness in the inverse units of mu.
    Returns I_FY up to the overall constant C (set to 1).
    """
    return mu_ch * _attenuation(mu_tot, mu_tot_out, d, theta_in_deg, theta_out_deg)


def correct_fy(I_fy: np.ndarray, mu_tot: np.ndarray, mu_tot_out: float, d: float,
               theta_in_deg: float, theta_out_deg: float) -> np.ndarray:
    """Invert the slab layer integral: recover the absorption-shaped spectrum.

    Channel-wise: apply to μ+ and μ− separately with the same (nonmagnetic)
    μ_tot.  Returns I_corr = I_FY · α/(1 − exp(−α d)), proportional to μ_ch
    with the SAME proportionality constant for all energies in the window
    (the constant C is not recoverable and not needed for sum-rule ratios
    within one corrected spectrum).
    """
    att = _attenuation(mu_tot, mu_tot_out, d, theta_in_deg, theta_out_deg)
    return np.asarray(I_fy, float) / att


def _attenuation(mu_tot: np.ndarray, mu_tot_out: float, d: float,
                 theta_in_deg: float, theta_out_deg: float) -> np.ndarray:
    """Slab factor [1 − exp(−α d)]/α, exact at α = 0 (thin limit: d)."""
    if not (0.0 < theta_in_deg <= 90.0 and 0.0 < theta_out_deg <= 90.0):
        raise ValueError("angles are measured from the surface: (0, 90] degrees")
    alpha = (np.asarray(mu_tot, float) / np.sin(np.radians(theta_in_deg))
             + float(mu_tot_out) / np.sin(np.radians(theta_out_deg)))
    z = alpha * d
    return d * np.where(z == 0.0, 1.0, -np.expm1(-z) / np.where(z == 0.0, 1.0, z))
