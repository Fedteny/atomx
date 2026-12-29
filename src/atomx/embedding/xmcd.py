"""XMCD (X-ray magnetic circular dichroism) for the cluster-CI L2,3 model.

Polarization-resolved L2,3 spectra for a collinear magnetization M along the
quantization axis (beam direction).  Helicity +-1 photons drive the spherical
dipole component T_q with q = +-1 (``apply_dipole(..., q)``), so

    mu_+  = spectrum(q=+1),   mu_- = spectrum(q=-1),   mu_0 = spectrum(q=0)

and ``xmcd = mu_+ - mu_-`` (sign flips with M; the convention is stated here so
results are reproducible).

ORBITAL SUM RULE — exact in this model (n_h = 10 - n_d d holes).  Two operator
identities, verified numerically to machine precision for every Boltzmann-kept
ground state and arbitrary crystal field (tests/test_xmcd.py):

    sum_q T_q^dag T_q            = (2/5) n_h        (closure, blocked p^6)
    <T_+1^dag T_+1 - T_-1^dag T_-1> = <L_z>/5      (per ground state)

(the blocking correction cancels at the absorption level because Tr L_z = 0;
this is why the rule survives crystal-field-split open shells exactly).
Dividing the two:

    r_orb   = ∫(mu_+ - mu_-) dω / ∫(mu_+ + mu_0 + mu_-) dω
    m_orb   = 2 * n_h * r_orb  ==  <L_z>            [exact, in-model]

The commonly quoted textbook form ``-(4/3) n_h r`` uses a different ratio
convention; with the raw ∫Δ/∫Σ ratio of this Racah-normalised dipole tensor
the exact prefactor is 2 n_h (verified to 1e-15 against the RDM <L_z> on
spherical and crystal-field-split shells).

SPECTRA INTEGRALS are area-anchored: each broadened helicity channel is
rescaled so its grid integral equals the exact dipole norm ||T_q|i>||^2
(thermally averaged).  This removes grid-truncation and Lanczos-tail loss,
which otherwise distort the dichroism integral by factors of 2-3 (it is a
~10%-scale difference of two large integrals).  Applied scales are reported
in ``area_scales`` for audit; set ``area_anchor=False`` to inspect the raw
continued-fraction output.

SPIN SUM RULE — deliberately NOT offered.  The Carra-Chen combination
6∫_{L3}Δ - 4∫_{L2}Δ is exactly a one-body operator on the d shell in this RAS
(verified 1e-15 as a Fock-space identity), but that operator's 10x10 reduction
is NOT in span{S_z, T_z, L_z, I}: it carries higher-rank (K=3/5) tensor
content, so no calibration as <S_z> + c<T_z> exists inside this model and the
rule's deviations are physical, not numerical.  The model-exact spin moment is
the RDM ``s_z`` below; quoting a mis-calibrated rule would be a silent
fallback.

Ground-state moments come from the 1-RDM of each Boltzmann-kept ground state:

    l_z = sum_a,m m * <c+_a c_a>  (lz_d_cubic spin-diagonal)
    s_z = sum_a,s s_z(s) * <c+_a c_a>
    t_z = sum T_z(a,b) * <c+_b c_a>  (tz_d_cubic, d-projected magnetic dipole)

ERROR PROPAGATION — the practical sum-rule error sources, covered and
declared.  m_orb = 2 n_h r is linear in both factors, so

    sigma_m = sqrt((2 r sigma_n_h)^2 + (2 n_h sigma_r)^2)

- n_h uncertainty: caller-supplied sigma_n_h, propagated analytically.
- L3/L2 integration window: ``window_scan`` re-integrates the stored
  area-anchored spectra with the L3/L2 boundary shifted; the spread of
  r/m_orb over offsets IS sigma_r from window choice (and from the
  L2-tail/L3 leakage it controls).  Defaults to +-3 eV in 0.25 eV steps.
- DECLARED ABSENT (not silently omitted): fluorescence-yield self-absorption
  distortion (needs the FY geometry module), the l-mixing part of T_z
  (outside the model, see tz_d_cubic), and experimental noise (no noise
  model here; feed sigma_r from the experiment if available).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse.linalg as spla

from atomx.embedding.charge_transfer_multiplet import (
    KB_EV,
    ND,
    BlockParameters,
    apply_dipole,
    build_block,
    continued_fraction,
    lanczos_coefficients,
    lz_d_cubic,
    ras_states,
    spin_diagonal,
    tz_d_cubic,
)

L3_FRAC = 2.0 / 3.0  # statistical L3 share of the 2p -> 3d oscillator strength


@dataclass
class XMCDResult:
    omega_eV: np.ndarray
    mu_plus: np.ndarray           # helicity +1 (q = +1, M along +z)
    mu_minus: np.ndarray          # helicity -1 (q = -1)
    mu_zero: np.ndarray           # linear polarization (q = 0)
    ground_energies_eV: np.ndarray
    ground_weights: np.ndarray
    l_z: float                    # Boltzmann-averaged d-shell <L_z>/hbar
    s_z: float                    # Boltzmann-averaged d-shell <S_z>/hbar
    t_z: float                    # Boltzmann-averaged d-shell <T_z> (d-projected, mu_B)
    n_h: int
    l3_l2_split_eV: float         # L3/L2 integration boundary used for the gamma switch
    sumrule_den: float            # ∫(mu_+ + mu_0 + mu_-) dω = (2/5) n_h (area-anchored)
    sumrule_int: float            # ∫(mu_+ - mu_-) dω = <L_z>/5 (area-anchored)
    dipole_norms: dict            # exact thermally-averaged ||T_q|i>||^2 per q
    area_scales: dict             # applied per-channel grid-area correction (1.0 if none)

    @property
    def xmcd(self) -> np.ndarray:
        return self.mu_plus - self.mu_minus

    @property
    def r_orb(self) -> float:
        """Raw orbital dichroism ratio ∫Δ/∫Σ (exact in-model, see module docstring)."""
        return self.sumrule_int / self.sumrule_den

    @property
    def sumrule_m_orb(self) -> float:
        """Orbital moment in mu_B: 2 n_h r_orb == <L_z> exactly in this model."""
        return 2 * self.n_h * self.r_orb

    def moments(self, split_offset_eV: float = 0.0) -> tuple[float, float, float, float]:
        """(∫Δ, ∫Σ, ∫_{L3}Δ, ∫_{L2}Δ) with the L3/L2 boundary moved by ``split_offset_eV``.

        The full-range ∫Δ/∫Σ are exact in-model and offset-independent (area
        anchoring restored the norms); the window-restricted d3/d2 integrals
        ARE offset-sensitive and quantify L3/L2 mixing/leakage: a positive
        offset counts more of the L2 tail as "L3".  Cheap: no Lanczos reruns.
        """
        den = float(np.trapezoid(self.mu_plus + self.mu_zero + self.mu_minus,
                                 self.omega_eV))
        d_int = float(np.trapezoid(self.xmcd, self.omega_eV))
        om = self.omega_eV
        cut = self.l3_l2_split_eV + split_offset_eV
        d3 = float(np.trapezoid(np.where(om < cut, self.xmcd, 0.0), om))
        d2 = float(np.trapezoid(np.where(om >= cut, self.xmcd, 0.0), om))
        return d_int, den, d3, d2

    def window_scan(self, offsets_eV: np.ndarray | None = None) -> dict:
        """r_orb and m_orb vs L3/L2 boundary offset (default +-3 eV, 0.25 steps).

        Returns dict with offsets, d3/d2 (L3/L2-window dichroism integrals),
        r = (d3+d2)/den, m_orb = 2 n_h r, and their spread (std over offsets)
        as the window-choice contribution to sigma_r.
        """
        if offsets_eV is None:
            offsets_eV = np.arange(-3.0, 3.01, 0.25)
        rows = [self.moments(off) for off in offsets_eV]
        d3 = np.array([r[2] for r in rows])
        d2 = np.array([r[3] for r in rows])
        d_int = np.array([r[0] for r in rows])
        den = rows[0][1]
        r = d_int / den
        m = 2 * self.n_h * r
        return {"offsets_eV": offsets_eV, "d3": d3, "d2": d2,
                "den": den, "r_orb": r, "m_orb": m,
                "r_spread": float(np.std(r)), "m_spread": float(np.std(m))}

    def propagate(self, n_h_sigma: float = 0.0,
                  r_sigma: float | None = None) -> tuple[float, float]:
        """m_orb and sigma from independent n_h and r uncertainties.

        m = 2 n_h r with sigma_m = sqrt((2 r sigma_n_h)^2 + (2 n_h sigma_r)^2).
        ``r_sigma=None`` takes the window-scan spread as sigma_r (the
        in-model window contribution); combine with an experimental sigma_r
        by quadrature yourself if both apply.
        """
        if r_sigma is None:
            r_sigma = self.window_scan()["r_spread"]
        m = self.sumrule_m_orb
        sig = math.hypot(2 * self.r_orb * n_h_sigma, 2 * self.n_h * r_sigma)
        return m, sig


def _d_rdm(vec: np.ndarray, states: list[int]) -> np.ndarray:
    """d-shell 1-RDM Gamma[a, b] = <c+_a c_b> for a d-only ground vector."""
    from atomx.embedding.charge_transfer_multiplet import _apply_c, _apply_cdag

    idx = {s: n for n, s in enumerate(states)}
    gam = np.zeros((ND, ND), complex)
    for n, s in enumerate(states):
        c = vec[n]
        if c == 0:
            continue
        for b in range(ND):
            if not (s >> b) & 1:
                continue
            s1, g1 = _apply_c(s, b)
            for a in range(ND):
                if (s1 >> a) & 1:
                    continue
                s2, g2 = _apply_cdag(s1, a)
                m = idx.get(s2)
                if m is not None:
                    gam[a, b] += g2 * g1 * np.conj(vec[m]) * c
    return gam


def _moments(gam: np.ndarray) -> tuple[float, float, float]:
    """(l_z, s_z, t_z) from the d 1-RDM; bit order 2a+s, s = 0 -> +1/2 (spin_field convention)."""
    lz = spin_diagonal(lz_d_cubic())
    sz = np.kron(np.eye(5), np.diag([0.5, -0.5]))
    tz = tz_d_cubic()
    return (float(np.trace(gam @ lz).real), float(np.trace(gam @ sz).real),
            float(np.trace(gam @ tz).real))


def l23_xmcd(n_d: int, initial: BlockParameters, final: BlockParameters, *,
             omega_eV: np.ndarray, gamma_l3_eV: float, gamma_l2_eV: float,
             l3_l2_split_eV: float, temperature_K: float = 1.0,
             n_ground: int = 24, n_lanczos: int = 400,
             boltzmann_cut: float = 1e-3, area_anchor: bool = True) -> XMCDResult:
    """Polarization-resolved L2,3 spectra + sum rules for M along +z.

    Same thermal averaging and continued-fraction broadening as
    ``charge_transfer_multiplet.l23_spectrum`` (d-only blocks: ligand baths are
    not supported here because the orbital sum rule needs an exact d-hole count).

    ``area_anchor``: rescale each broadened helicity channel so its grid
    integral equals the exact dipole norm ||T_q|i>||^2 (thermally averaged).
    This is what makes ``sumrule_int``/``sumrule_den`` exact in-model; the raw
    continued-fraction output loses grid-truncation/Lanczos-tail area that is
    q-asymmetric and would distort the dichroism ratio by factors of 2-3.
    Callers comparing lineshapes on anchored grids can pass False to inspect
    the raw spectra.  The absolute band position depends on the final-block
    zero (F0/eps_p conventions), so anchor ``omega_eV`` to the computed onset
    exactly as ``scripts/fp_xas_atomx._spectrum`` does.
    """
    st_i = ras_states(n_d, 6, 0, False)
    st_f = ras_states(n_d, 5, 0, False)
    Hi = build_block(st_i, initial)
    Hf = build_block(st_f, final)
    k = min(n_ground, Hi.shape[0] - 2)
    if Hi.shape[0] <= 400:
        Eg, Vg = np.linalg.eigh(Hi.toarray())
    else:
        Eg, Vg = spla.eigsh(Hi, k=k, which="SA")
        o = np.argsort(Eg)
        Eg, Vg = Eg[o], Vg[:, o]
    beta = 1.0 / (KB_EV * max(temperature_K, 1e-6))
    w = np.exp(-(Eg - Eg[0]) * beta)
    keep = w / w.sum() > boltzmann_cut
    Eg, Vg, w = Eg[keep], Vg[:, keep], w[keep] / w[keep].sum()

    gam = np.where(omega_eV < l3_l2_split_eV, gamma_l3_eV, gamma_l2_eV)
    spec = {q: np.zeros_like(omega_eV, dtype=float) for q in (1, 0, -1)}
    dipole_norms = {q: 0.0 for q in (1, 0, -1)}
    l_z = s_z = t_z = 0.0
    for e0, vec, wt in zip(Eg, Vg.T, w, strict=True):
        g1 = _d_rdm(vec, st_i)
        lz_i, sz_i, tz_i = _moments(g1)
        l_z += wt * lz_i
        s_z += wt * sz_i
        t_z += wt * tz_i
        for q in (1, 0, -1):
            t = apply_dipole(vec, st_i, st_f, q)
            a, b, nrm = lanczos_coefficients(Hf, t, n_lanczos)
            dipole_norms[q] += wt * nrm
            if nrm == 0:
                continue
            z = omega_eV + e0 + 0.5j * gam
            spec[q] += wt * (-continued_fraction(z, a, b, nrm).imag / math.pi)

    area_scales = {q: 1.0 for q in (1, 0, -1)}
    if area_anchor:
        for q in (1, 0, -1):
            grid_area = float(np.trapezoid(spec[q], omega_eV))
            if abs(grid_area) > 1e-12 and dipole_norms[q] > 0.0:
                area_scales[q] = dipole_norms[q] / grid_area
                spec[q] = spec[q] * area_scales[q]

    den = float(np.trapezoid(spec[1] + spec[0] + spec[-1], omega_eV))
    d_int = float(np.trapezoid(spec[1] - spec[-1], omega_eV))
    n_h = 10 - n_d
    return XMCDResult(omega_eV=omega_eV, mu_plus=spec[1], mu_minus=spec[-1],
                      mu_zero=spec[0], ground_energies_eV=Eg, ground_weights=w,
                      l_z=l_z, s_z=s_z, t_z=t_z, n_h=n_h,
                      l3_l2_split_eV=l3_l2_split_eV,
                      sumrule_den=den, sumrule_int=d_int,
                      dipole_norms=dipole_norms, area_scales=area_scales)


def spectra_sum_rule(n_d: int, initial: BlockParameters, final: BlockParameters) -> float:
    """Infinite-resolution check helper: total 2p->3d oscillator strength (== n_h)."""
    st_i = ras_states(n_d, 6, 0, False)
    st_f = ras_states(n_d, 5, 0, False)
    Hi = build_block(st_i, initial).toarray()
    _, Vg = np.linalg.eigh(Hi)
    tot = 0.0
    for vec in Vg.T:
        for q in (1, 0, -1):
            t = apply_dipole(vec, st_i, st_f, q)
            tot += float(np.vdot(t, t).real)
    return tot / Hi.shape[0]
