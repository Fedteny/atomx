"""K-edge pre-edge (1s -> 3d electric quadrupole) for the cluster-CI 3d model.

Symmetry complement to the L2,3 edge (roadmap item 6): the E2 pre-edge
1s^2 3d^n -> 1s^1 3d^(n+1) probes the same 3d crystal field and d-d multiplet
as the L edge but with a 1s core hole, which has NO spin-orbit and only a
monopole (F0sd) interaction with the d shell.  Same ``BlockParameters`` d-side
inputs as the L-edge path (h_d, zeta_d, F0dd/F2dd/F4dd, spin_field); the 2p
specific fields (zeta_p, pd dict, eps_p, ligand/bath shells) are not used.

Bit layout (self-contained, d-only v1): d bits 0..9 (2a+s cubic, as
everywhere), 1s core bits 10..11 (NK = 2 spin-orbitals, l = 0 -> no core SOC).
Ligand baths are not supported in v1: the pre-edge final state count
(n_d+1 electrons on 10 d spin-orbitals) is small, but a ligand-hole RAS would
need the 1s bits folded into the shared bit layout — declared gap, not a
silent fallback.

Exact anchors (tests/test_kedge.py):

* E2 tensor:  t[(d,s,q)] = <3d m_d=q, s|C^2_q|1s m=0, s> = conj(T[a,q+2])
  gaunt(2, q, 2, 0, 0); verified element-by-element against ``gaunt``.
* Closure:  sum_q sum_{m_d} |gaunt(2, m_d, 2, 0, 0)|^2 = 1 per 1s
  spin-orbital, hence the total reachable E2 strength for 1s^2 3d^0 is 2.0
  (both 1s spins) in Racah-normalised units; for 1s^2 3d^10 it is exactly 0.

NOT provided (declared): absolute E2 intensities (need the radial
<3d|r^2|1s> integral, which the cluster model does not carry — spectra are
proportional to |radial|^2 with energy structure and relative weights exact);
the dipole 1s->4p channel and the continuum; ligand-hole RAS.  The monopole
F0sd shifts the edge centroid only (constant within a fixed-n_d block) and
drops out of all relative-energy statements.
"""
from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from atomx.embedding.charge_transfer_multiplet import (
    _T,
    KB_EV,
    ND,
    BlockParameters,
    _apply_c,
    _apply_cdag,
    build_block,
    continued_fraction,
    d_soc_matrix,
    gaunt,
    lanczos_coefficients,
    spin_diagonal,
)

NK = 2                  # 1s core spin-orbitals (bits ND..ND+NK-1)
NTK = ND + NK           # 12 spin-orbitals total (d + 1s)


@functools.lru_cache(maxsize=1)
def e2_cubic() -> dict:
    """t[(d_bit, s_bit, q)] = <d_a s|C^2_q|1s s> for the operator sum t c+_d c_s.

    l = 0 -> m_s = 0, so the Gaunt selection rule q = m_d - m_s leaves one m_d
    per q:  m_d = q in {-2, -1, 0, 1, 2}.
    """
    T = _T()
    t = {}
    for a in range(5):
        for q in (-2, -1, 0, 1, 2):
            v = np.conj(T[a, q + 2]) * gaunt(2, q, 2, 0, 0)
            if abs(v) < 1e-14:
                continue
            for s in (0, 1):
                t[(2 * a + s, ND + s, q)] = t.get((2 * a + s, ND + s, q), 0.0) + v
    return t


def ras_states_k(n_d0: int, n_core: int) -> list[int]:
    """Determinants of the K-edge RAS: n_core 1s electrons (0..2) and n_d0 d electrons."""
    out = []
    core_sets = list(itertools.combinations(range(NK), n_core))
    for dset in itertools.combinations(range(ND), n_d0):
        d = sum(1 << i for i in dset)
        for cset in core_sets:
            out.append(d | (sum(1 << i for i in cset) << ND))
    return sorted(out)


def k_one_body(par: BlockParameters, *, n_core: int, F0sd: float = 0.0,
               eps_1s: float = 0.0) -> np.ndarray:
    """12x12 one-body for the K-edge layout.

    d block: h_d + d-SOC + spin_field + F0sd*n_core*I (the monopole 1s-3d
    interaction is constant within a fixed-(n_core, n_d) block, folded into
    the d diagonal exactly as the closed-core pd field is on the L-edge path).
    Core block: eps_1s * I_2, no SOC (l = 0); eps_1s only shifts the absolute
    edge position and drops out of all relative-energy statements.
    """
    h = np.zeros((NTK, NTK), complex)
    h[:ND, :ND] = spin_diagonal(par.h_d) + (d_soc_matrix(par.zeta_d) if par.zeta_d else 0.0)
    if par.spin_field:
        h[:ND, :ND] += par.spin_field * np.kron(np.eye(5), np.diag([0.5, -0.5]))
    if F0sd:
        h[:ND, :ND] += F0sd * n_core * np.eye(ND)
    h[ND:NTK, ND:NTK] = eps_1s * np.eye(NK)
    return h


def kedge_block(states: list[int], par: BlockParameters, *, n_core: int,
                F0sd: float = 0.0, eps_1s: float = 0.0, fast: bool = True) -> sp.csr_matrix:
    """K-edge block Hamiltonian: d-d table on d bits, no p-d terms (1s has k = 0 only)."""
    return build_block(states, par, fast=fast,
                       one_body=k_one_body(par, n_core=n_core, F0sd=F0sd, eps_1s=eps_1s))


def apply_e2(vec: np.ndarray, states_i: list[int], states_f: list[int], q: int) -> np.ndarray:
    """Q_q = sum <d|C^2_q|1s> c+_d c_1s acting on an initial-block vector."""
    idx_f = {s: n for n, s in enumerate(states_f)}
    out = np.zeros(len(states_f), complex)
    terms = [(d, s, v) for (d, s, qq), v in e2_cubic().items() if qq == q]
    for n, s in enumerate(states_i):
        a = vec[n]
        if a == 0:
            continue
        for d, sc, v in terms:
            if not (s >> sc) & 1 or (s >> d) & 1:
                continue
            s1, g1 = _apply_c(s, sc)
            s2, g2 = _apply_cdag(s1, d)
            m = idx_f.get(s2)
            if m is not None:
                out[m] += v * g1 * g2 * a
    return out


@dataclass
class KedgeResult:
    omega_eV: np.ndarray
    spectrum: np.ndarray           # isotropic (sum over q = -2..2), unit Lanczos area
    ground_energies_eV: np.ndarray
    ground_weights: np.ndarray
    sum_rule: float                # total reachable E2 strength (blocked-subtracted)


def kedge_spectrum(n_d: int, initial: BlockParameters, final: BlockParameters, *,
                   omega_eV: np.ndarray, gamma_eV: float, F0sd: float = 0.0,
                   temperature_K: float = 300.0, n_ground: int = 24,
                   n_lanczos: int = 400, boltzmann_cut: float = 1e-3) -> KedgeResult:
    """Isotropic K pre-edge spectrum: thermal average over 1s^2 3d^n initial states,
    E2 sum over q = -2..2, single Lorentzian FWHM ``gamma_eV``.

    ``initial``/``final`` are d-side BlockParameters (as for the L-edge); only
    h_d, zeta_d, F0dd/F2dd/F4dd and spin_field are read.  ``F0sd`` (1s-3d
    monopole, eV) shifts the edge centroid; relative structure is F0sd-free.
    """
    st_i = ras_states_k(n_d, 2)
    st_f = ras_states_k(n_d + 1, 1)
    Hi = kedge_block(st_i, initial, n_core=2, F0sd=F0sd)
    Hf = kedge_block(st_f, final, n_core=1, F0sd=F0sd)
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

    gam = np.full_like(omega_eV, gamma_eV, dtype=float)
    spec = np.zeros_like(omega_eV, dtype=float)
    srule = 0.0
    for e0, vec, wt in zip(Eg, Vg.T, w, strict=True):
        for q in (-2, -1, 0, 1, 2):
            t = apply_e2(vec, st_i, st_f, q)
            a, b, nrm = lanczos_coefficients(Hf, t, n_lanczos)
            srule += wt * nrm
            if nrm == 0:
                continue
            z = omega_eV + e0 + 0.5j * gam
            spec += wt * (-continued_fraction(z, a, b, nrm).imag / math.pi)
    return KedgeResult(omega_eV=omega_eV, spectrum=spec, ground_energies_eV=Eg,
                       ground_weights=w, sum_rule=srule)


def kedge_sticks(n_d: int, initial: BlockParameters, final: BlockParameters, *,
                 F0sd: float = 0.0, temperature_K: float = 300.0,
                 boltzmann_cut: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Full-diagonalization E2 sticks: (energies relative to the intensity-weighted
    mean transition energy, isotropic strengths).  Used as the exact reference
    for the Lanczos path and for cross-edge comparisons."""
    st_i = ras_states_k(n_d, 2)
    st_f = ras_states_k(n_d + 1, 1)
    Hi = kedge_block(st_i, initial, n_core=2, F0sd=F0sd).toarray()
    Hf = kedge_block(st_f, final, n_core=1, F0sd=F0sd).toarray()
    Eg, Vg = np.linalg.eigh(Hi)
    Ef, Vf = np.linalg.eigh(Hf)
    beta = 1.0 / (KB_EV * max(temperature_K, 1e-6))
    w = np.exp(-(Eg - Eg[0]) * beta)
    keep = w / w.sum() > boltzmann_cut
    Eg, Vg, w = Eg[keep], Vg[:, keep], w[keep] / w[keep].sum()
    sticks: dict[float, float] = {}
    for e0, vec, wt in zip(Eg, Vg.T, w, strict=True):
        for q in (-2, -1, 0, 1, 2):
            t = apply_e2(vec, st_i, st_f, q)
            amp = Vf.conj().T @ t
            for ef, a in zip(Ef, amp, strict=True):
                if abs(a) ** 2 > 1e-16:
                    key = round(float(ef - e0), 9)
                    sticks[key] = sticks.get(key, 0.0) + wt * abs(a) ** 2
    e = np.array(sorted(sticks))
    a = np.array([sticks[x] for x in e])
    order = np.argsort(e)
    e, a = e[order], a[order]
    e_bar = float(np.sum(e * a) / np.sum(a))
    return e - e_bar, a


def e2_total_strength(n_d: int, initial: BlockParameters) -> float:
    """Total reachable E2 strength averaged over the full initial eigensystem.

    Independent of the final Hamiltonian (the E2 operator's reachable space is
    1s^1 3d^(n+1) regardless of the final-state couplings).  Equals the sum over
    empty d spin-orbitals of |gaunt(2, m_d, 2, 0, 0)|^2: 2.0 for d^0 (both 1s
    spins), 0.0 for d^10, m-weighted otherwise (spherical d^n: n_h/5 per spin
    summed over both spins -> n_h x 2/10 only when m-blocking is uniform).
    """
    st_i = ras_states_k(n_d, 2)
    st_f = ras_states_k(n_d + 1, 1)
    Hi = kedge_block(st_i, initial, n_core=2).toarray()
    _, Vg = np.linalg.eigh(Hi)
    tot = 0.0
    for vec in Vg.T:
        for q in (-2, -1, 0, 1, 2):
            t = apply_e2(vec, st_i, st_f, q)
            tot += float(np.vdot(t, t).real)
    return tot / Hi.shape[0]
