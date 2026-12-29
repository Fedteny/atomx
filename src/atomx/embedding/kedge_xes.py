"""K-edge Kalpha XES (2p -> 1s emission) for the 1s/2p/3d cluster.

Physics and scope (declared, not silent):
- Ground of the experiment: 1s^2 2p^6 3d^N.  K ionization makes the
  core-ionized state 1s^1 2p^6 3d^N (the "initial" state of the decay);
  the emission 2p -> 1s leaves final states 1s^2 2p^5 3d^N* (dd
  excitations in the final state are the Kalpha satellite structure).
- This is the sudden/closure picture of XES: the emission spectrum of the
  core-ionized cluster.  No KH detuning bookkeeping is needed because the
  intermediate (K-ionized) state is an eigenstate of its own sector; the
  incident-energy dependence above threshold is a smooth overall scale.
- 1s has l = 0, so 1s-2p and 1s-3d Coulomb are PURE MONOPOLES: inside a
  fixed-(n_1s, n_2p) sector they reduce to one-body shifts (the core-hole
  potential).  The only two-body tables are the reused 2p-3d Slater
  (pd_coulomb, rebased) and 3d-3d Slater (coulomb_cubic).
- Multiplet: 2p SOC (zeta_2p of the EMISSION hole — Kalpha1/Kalpha2 doublet),
  2p-3d Slater (F0pd, F2pd, G1pd, G3pd), 3d-3d Slater, 3d crystal field +
  3d SOC (same conventions as charge_transfer_multiplet).
- Declared gap: no bath/CT degree of freedom yet (d-only); adding the
  converged DMFT bath is the same extension as core_spectra R12.

Bit layout (18 spin-orbitals):
  3d (cubic, 2a+s)  bits  0.. 9
  1s (m=0, s)       bits 10..11
  2p (m+1)+3s       bits 12..17
"""
from __future__ import annotations

import itertools

import numpy as np

from atomx.embedding.abacus_cf import cubic_to_spherical_5
from atomx.embedding.charge_transfer_multiplet import BlockParameters, gaunt
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table
from atomx.embedding.impurity import _soc_matrix

ND = 10
NS1 = 10          # 1s bit offset
NP2 = 12          # 2p bit offset
NT = 18


def s_index(spin: int) -> int:
    """1s spin-orbital (m = 0): bits 10..11."""
    return NS1 + spin


def p_index(m: int, spin: int) -> int:
    """2p spin-orbital in the core_spectra core order: NP2 + (m+1) + 3*spin."""
    return NP2 + (m + 1) + 3 * spin


def ras_states_kx(n_d: int, n_s: int, n_p: int) -> list[int]:
    """Determinants with n_d electrons (bits 0..9), n_s 1s, n_p 2p electrons."""
    out = []
    for dset in itertools.combinations(range(ND), n_d):
        d = sum(1 << i for i in dset)
        for sset in itertools.combinations(range(2), n_s):
            s = sum(1 << (NS1 + i) for i in sset)
            for pset in itertools.combinations(range(6), n_p):
                p = sum(1 << (NP2 + i) for i in pset)
                out.append(d | s | p)
    return sorted(out)


def emission_dipole() -> dict:
    """t[(s_bit, p_bit, q)] = <1s s|C^1_q|2p m s> for D = sum t c+_s c_p (emission).

    Only q = -m survives the 3j triangle (s has m = 0); spin-diagonal.
    """
    t = {}
    for m in (-1, 0, 1):
        v = gaunt(0, 0, 1, 1, m)
        if abs(v) < 1e-15:
            continue
        for s in (0, 1):
            t[(s_index(s), p_index(m, s), -m)] = v
    return t


def pd_coulomb_kx(PD: dict) -> dict:
    """2p-3d Coulomb terms rebased from the core_spectra NS=20 layout to NP2=12.

    Returns (i, j, k, l, v) of sum v c+_i c+_j c_l c_k with i in 2p, j in 3d
    (same term ordering and factors as core_spectra.pd_coulomb).
    """
    from atomx.embedding import core_spectra as cs
    return {tuple(x - 8 if x >= cs.NS else x for x in key): v
            for key, v in cs.pd_coulomb(PD).items()}


def _two_body(H, states, terms):
    from atomx.embedding.ed_dmft import _apply_c, _apply_cdag
    idx = {s: n for n, s in enumerate(states)}
    for n, s in enumerate(states):
        for i, j, k, l, v in terms:
            if not (s >> k) & 1:
                continue
            s1, g1 = _apply_c(s, k)
            if s1 is None or (s1 >> l) & 1:
                continue
            s2, g2 = _apply_c(s1, l)
            if s2 is None:
                continue
            s3, g3 = _apply_cdag(s2, j)
            if s3 is None:
                continue
            s4, g4 = _apply_cdag(s3, i)
            if s4 is None:
                continue
            m = idx.get(s4)
            if m is not None:
                H[m, n] += v * g4 * g3 * g2 * g1


def build_kx_sector(n_d: int, n_s: int, n_p: int, *, block: BlockParameters,
                    PD: dict, U_sp: float = 0.0, U_sd: float = 0.0,
                    eps_1s: float = 0.0, eps_2p: float = 0.0) -> tuple[list[int], np.ndarray]:
    """Hamiltonian of the (n_d, n_s, n_p) sector (eV).

    One-body: 3d block (h_d + zeta_d + spin_field from ``block``), 2p on-site
    eps_2p + SOC zeta_p (block.zeta_p), 1s eps_1s; monopole core shifts
    U_sp*n_s per 2p electron, U_sd*n_s per d electron (n_s = 1 or 2 in the
    two physical sectors).  Two-body: 2p-3d Slater (PD), 3d-3d Slater (block).
    """
    st = ras_states_kx(n_d, n_s, n_p)
    H = np.zeros((len(st), len(st)), complex)
    maskd = (1 << ND) - 1
    table_dd = interaction_table(coulomb_cubic({"F0": block.F0dd, "F2": block.F2dd,
                                                "F4": block.F4dd}))
    idx = {s: n for n, s in enumerate(st)}
    for n, s in enumerate(st):
        nd = bin(s & maskd).count("1")
        H[n, n] += eps_1s * n_s + eps_2p * n_p + U_sp * n_s * n_p + U_sd * n_s * nd
    # d-d interaction: action table on the lowest 10 bits (same pattern as
    # core_spectra.build_core_sector); 1s/2p bits are spectators
    for n, s in enumerate(st):
        d, rest = s & maskd, s >> ND
        for d2, amp in table_dd[d]:
            H[idx[d2 | (rest << ND)], n] += amp
    # 2p-3d Slater: term list (i in 2p, j in 3d, v of sum v c+_i c+_j c_l c_k)
    _two_body(H, st, [(i, j, k, l, v) for (i, j, k, l), v in pd_coulomb_kx(PD).items()
                      if abs(v) > 1e-12])
    # 3d one-body (cubic h_d + SOC + spin_field) in the cubic bit order
    T = cubic_to_spherical_5()
    U2 = np.kron(T, np.eye(2))
    h1 = U2 @ _soc_matrix(block.zeta_d, l=2) @ U2.conj().T
    h1 += np.kron(block.h_d, np.eye(2))
    if getattr(block, "spin_field", 0.0):
        h1 += block.spin_field * np.kron(np.eye(5), np.diag([0.5, -0.5]))
    # 2p SOC in the (m+1)+3s order
    zeta_p = block.zeta_p or 0.0
    soc_p = _soc_matrix(zeta_p, l=1)   # rows 2*(m+1)+s
    for i in range(6):
        for j in range(6):
            if abs(soc_p[i, j]) > 1e-15:
                pi, pj = NP2 + (i // 2) + 3 * (i % 2), NP2 + (j // 2) + 3 * (j % 2)
                _embed_one_body(H, st, pi, pj, soc_p[i, j])
    for i in range(10):
        for j in range(10):
            if abs(h1[i, j]) > 1e-15:
                _embed_one_body(H, st, i, j, h1[i, j])
    return st, 0.5 * (H + H.conj().T)


def _embed_one_body(H, states, i, j, v):
    from atomx.embedding.ed_dmft import _apply_c, _apply_cdag
    idx = {s: n for n, s in enumerate(states)}
    for n, s in enumerate(states):
        if not (s >> j) & 1:
            continue
        s1, g1 = _apply_c(s, j)
        if s1 is None or (s1 >> i) & 1:
            continue
        s2, g2 = _apply_cdag(s1, i)
        m = idx.get(s2)
        if m is not None:
            H[m, n] += v * g2 * g1


def kalpha_sticks(block: BlockParameters, PD: dict, n_d: int, *,
                  U_sp: float, U_sd: float, eps_1s: float = 0.0, eps_2p: float = 0.0):
    """Kalpha emission sticks: 1s^1 2p^6 3d^N -> 1s^2 2p^5 3d^N + photon.

    Returns (photon_eV, amps): photon energy = E_ion - E_final (positive),
    amps = |<f|D|i>|^2 for the lowest initial state (T = 0).  Sticks are
    per initial state; callers thermal-average if needed (small sectors here).
    """
    st_i, H_i = build_kx_sector(n_d, 1, 6, block=block, PD=PD,
                                U_sp=U_sp, U_sd=U_sd, eps_1s=eps_1s, eps_2p=eps_2p)
    st_f, H_f = build_kx_sector(n_d, 2, 5, block=block, PD=PD,
                                U_sp=U_sp, U_sd=U_sd, eps_1s=eps_1s, eps_2p=eps_2p)
    E_i, V_i = np.linalg.eigh(H_i)
    E_f, V_f = np.linalg.eigh(H_f)
    t = emission_dipole()
    # emission D maps ion determinants -> final determinants (c+_1s c_2p) in SD space
    from scipy import sparse

    from atomx.embedding.ed_dmft import _apply_c, _apply_cdag
    fidx = {ss: k for k, ss in enumerate(st_f)}
    rows, cols, vals = [], [], []
    for (sb, pb, _q), v in t.items():
        for n, s in enumerate(st_i):
            if not (s >> pb) & 1 or (s >> sb) & 1:
                continue
            s1, g1 = _apply_c(s, pb)
            s2, g2 = _apply_cdag(s1, sb)
            m = fidx.get(s2)
            if m is None:
                continue
            rows.append(m)
            cols.append(n)
            vals.append(v * g2 * g1)
    D = sparse.csr_matrix((vals, (rows, cols)), shape=(len(st_f), len(st_i)))
    A = V_f.conj().T @ (D @ V_i[:, 0])
    return E_i[0] - E_f, np.abs(A) ** 2
