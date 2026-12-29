"""XMCD (X-ray magnetic circular dichroism) for the cluster-CI L2,3 model.

Polarization-resolved L2,3 spectra for a collinear magnetization M along the
quantization axis (beam direction).  Helicity +-1 photons drive the spherical
dipole component T_q with q = +-1 (``apply_dipole(..., q)``), so

    mu_+  = spectrum(q=+1),   mu_- = spectrum(q=-1),   mu_0 = spectrum(q=0)

and ``xmcd = mu_+ - mu_-`` (sign flips with M; the convention is stated here so
results are reproducible).

Sum rules (n_h = 10 - n_d d holes; signs locked by the internal consistency
gate in tests/test_xmcd.py, which compares against the model's own Boltzmann-
averaged ground moments from the d-shell one-particle RDM):

    r_orb = ∫(mu_+ - mu_-) dω / ∫(mu_+ + mu_0 + mu_-) dω
    m_orb = -(4/3) * n_h * r_orb                          [mu_B, Thole]

The SPIN sum rule (Carra-Chen, L3/L2-resolved dichroism) is NOT offered:
its exactness rests on angular assumptions about the resolved edge integrals
that do not hold in this RAS (p^5 d^{n+1}, discrete) final space — calibrated
internally it does not reproduce 2<S_z> on spherical shells (ratio 3.85 for
d8, exact 0 for d5).  The model-exact spin moment is the RDM ``s_z`` below;
quoting a mis-calibrated rule would be a silent fallback.

CAVEAT (operator coverage declared at the interface): the textbook prefactors
are EXACT only when Pauli blocking of the d shell is orbital-independent
(spherical shells, tested in tests/test_xmcd.py: operator identity
T_{+1}T_{+1}† - T_{-1}T_{-1}† = (1/5) L_z holds to 1e-16, and the closure
sum_q T_q†T_q = (2/5) n_h).  With a crystal-field-split open shell the
blocking term is two-body and the textbook extractions deviate (measured: NiO
FP-Aci m_orb rule 0.73 vs model <L_z> 0.38).  For low-symmetry compounds the
RDM moments ``l_z``/``s_z`` below are the primary, model-exact output; the
sum-rule numbers are approximate diagnostics.

Ground-state moments come from the 1-RDM of each Boltzmann-kept ground state:

    l_z = sum_a,m m * <c+_a c_a>  (lz_d_cubic spin-diagonal)
    s_z = sum_a,s s_z(s) * <c+_a c_a>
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
    n_h: int
    sumrule_den: float            # ∫(mu_+ + mu_0 + mu_-) dω = (2/5) n_h
    sumrule_int: float            # ∫(mu_+ - mu_-) dω over the full grid

    @property
    def xmcd(self) -> np.ndarray:
        return self.mu_plus - self.mu_minus

    @property
    def r_orb(self) -> float:
        """Raw orbital dichroism ratio ∫Δ/∫Σ (textbook-prefactor caveat above)."""
        return self.sumrule_int / self.sumrule_den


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


def _moments(gam: np.ndarray) -> tuple[float, float]:
    """(l_z, s_z) from the d 1-RDM; bit order 2a+s, s = 0 -> +1/2 (spin_field convention)."""
    lz = spin_diagonal(lz_d_cubic())
    sz = np.kron(np.eye(5), np.diag([0.5, -0.5]))
    return float(np.trace(gam @ lz).real), float(np.trace(gam @ sz).real)


def l23_xmcd(n_d: int, initial: BlockParameters, final: BlockParameters, *,
             omega_eV: np.ndarray, gamma_l3_eV: float, gamma_l2_eV: float,
             l3_l2_split_eV: float, temperature_K: float = 1.0,
             n_ground: int = 24, n_lanczos: int = 400,
             boltzmann_cut: float = 1e-3) -> XMCDResult:
    """Polarization-resolved L2,3 spectra + sum rules for M along +z.

    Same thermal averaging and continued-fraction broadening as
    ``charge_transfer_multiplet.l23_spectrum`` (d-only blocks: ligand baths are
    not supported here because the orbital sum rule needs an exact d-hole count).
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
    l_z = s_z = 0.0
    for e0, vec, wt in zip(Eg, Vg.T, w, strict=True):
        g1 = _d_rdm(vec, st_i)
        lz_i, sz_i = _moments(g1)
        l_z += wt * lz_i
        s_z += wt * sz_i
        for q in (1, 0, -1):
            t = apply_dipole(vec, st_i, st_f, q)
            a, b, nrm = lanczos_coefficients(Hf, t, n_lanczos)
            if nrm == 0:
                continue
            z = omega_eV + e0 + 0.5j * gam
            spec[q] += wt * (-continued_fraction(z, a, b, nrm).imag / math.pi)

    den = float(np.trapezoid(spec[1] + spec[0] + spec[-1], omega_eV))
    d_int = float(np.trapezoid(spec[1] - spec[-1], omega_eV))
    n_h = 10 - n_d
    return XMCDResult(omega_eV=omega_eV, mu_plus=spec[1], mu_minus=spec[-1],
                      mu_zero=spec[0], ground_energies_eV=Eg, ground_weights=w,
                      l_z=l_z, s_z=s_z, n_h=n_h,
                      sumrule_den=den, sumrule_int=d_int)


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
