"""K-edge Kalpha/Kbeta XES (np -> 1s emission, n = 2, 3) for the 1s/2p/3p/3d
cluster.

Physics and scope (declared, not silent):
- Ground of the experiment: 1s^2 2p^6 3p^6 3d^N.  K ionization makes the
  core-ionized state 1s^1 2p^6 3p^6 3d^N (the "initial" state of the decay);
  the emission np -> 1s leaves final states 1s^2 2p^6 3p^5 3d^N* (dd
  excitations in the final state are the Kbeta satellite structure; for
  Kalpha the 2p^5 final states carry it).
- This is the sudden/closure picture of XES: the emission spectrum of the
  core-ionized cluster.  No KH detuning bookkeeping is needed because the
  intermediate (K-ionized) state is an eigenstate of its own sector; the
  incident-energy dependence above threshold is a smooth overall scale.
- 1s has l = 0, so ALL 1s Coulomb terms (1s-2p, 1s-3p, 1s-3d) are PURE
  MONOPOLES: inside a fixed-(n_1s, n_np) sector they reduce to one-body
  shifts (the core-hole potential).  The two-body tables are the np-3d
  Slater (pd_coulomb angular structure, rebased) and 3d-3d Slater
  (coulomb_cubic).
- Closed-shell spectators (declared, not silently dropped):
  * 2p^6 in the Kbeta sectors is spherical, so the 2p-3d MULTIPOLE part
    vanishes; its F0 part is constant within a fixed-configuration sector
    and cancels in photon energies (kept as the U_2p3d monopole shift).
  * np^5 (n = 2, 3) has a single term (^2P), so the np-np multipole is a
    constant within the sector and is dropped; np-np F0 is likewise a
    constant and cancels in photon energies.
- Multiplet: np SOC (zeta of the EMISSION hole — the doublet), np-3d Slater
  (F0pd, F2pd, G1pd, G3pd of the EMISSION shell), 3d-3d Slater, 3d crystal
  field + 3d SOC (same conventions as charge_transfer_multiplet).
- Declared gap: no bath/CT degree of freedom yet (d-only); adding the
  converged DMFT bath is the same extension as core_spectra R12.

Bit layout:
  Kalpha (18 spin-orbitals):
    3d (cubic, 2a+s)  bits  0.. 9
    1s (m=0, s)       bits 10..11
    2p (m+1)+3s       bits 12..17
  Kbeta (24 spin-orbitals): adds 3p (m+1)+3s at bits 18..23; 2p is a fixed
    spectator at 6 electrons.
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
NP3 = 18          # 3p bit offset
NT = 18
NT3 = 24


def s_index(spin: int) -> int:
    """1s spin-orbital (m = 0): bits 10..11."""
    return NS1 + spin


def p_index(m: int, spin: int, offset: int = NP2) -> int:
    """np spin-orbital in the core_spectra core order: offset + (m+1) + 3*spin."""
    return offset + (m + 1) + 3 * spin


def ras_states_kx(n_d: int, n_s: int, n_p: int, n_q: int | None = None) -> list[int]:
    """Determinants with n_d electrons (bits 0..9), n_s 1s, n_p 2p electrons.

    For Kbeta (n_q not None) a 3p shell at bits NP3..NP3+5 with n_q electrons
    is added; the 2p count is then the fixed spectator occupation (6).
    """
    out = []
    for dset in itertools.combinations(range(ND), n_d):
        d = sum(1 << i for i in dset)
        for sset in itertools.combinations(range(2), n_s):
            s = sum(1 << (NS1 + i) for i in sset)
            for pset in itertools.combinations(range(6), n_p):
                p = sum(1 << (NP2 + i) for i in pset)
                if n_q is None:
                    out.append(d | s | p)
                else:
                    for qset in itertools.combinations(range(6), n_q):
                        q = sum(1 << (NP3 + i) for i in qset)
                        out.append(d | s | p | q)
    return sorted(out)


def emission_dipole(offset: int = NP2) -> dict:
    """t[(s_bit, p_bit, q)] = <1s s|C^1_q|np m s> for D = sum t c+_s c_p (emission).

    Only q = -m survives the 3j triangle (s has m = 0); spin-diagonal.
    The l = 1 angular form is identical for 2p and 3p (only the radial
    integral differs, which is an overall scale outside this operator).
    """
    t = {}
    for m in (-1, 0, 1):
        v = gaunt(0, 0, 1, 1, m)
        if abs(v) < 1e-15:
            continue
        for s in (0, 1):
            t[(s_index(s), p_index(m, s, offset), -m)] = v
    return t


def pd_coulomb_kx(PD: dict, offset: int = NP2) -> dict:
    """np-3d Coulomb terms rebased from the core_spectra NS=20 layout to ``offset``.

    The angular structure of pd_coulomb depends only on l(p) = 1, l(d) = 2,
    so the same table serves 2p-3d (offset NP2) and 3p-3d (offset NP3) with
    different radial integrals.  Returns (i, j, k, l, v) of
    sum v c+_i c+_j c_l c_k with i in np, j in 3d (same term ordering and
    factors as core_spectra.pd_coulomb).
    """
    from atomx.embedding import core_spectra as cs
    shift = cs.NS - offset
    return {tuple(x - shift if x >= cs.NS else x for x in key): v
            for key, v in cs.pd_coulomb(PD).items()}


def _two_body(H, states, terms):
    from atomx.embedding import core_spectra as cs
    idx = {s: n for n, s in enumerate(states)}
    for n, s in enumerate(states):
        for i, j, k, l, v in terms:
            s4, g = cs._apply4(s, i, j, l, k)
            if s4 is None:
                continue
            m = idx.get(s4)
            if m is not None:
                H[m, n] += v * g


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
    # 3d one-body (cubic h_d + SOC + spin_field)
    _d_one_body(H, st, block)
    # 2p SOC in the (m+1)+3s order
    _p_soc(H, st, NP2, block.zeta_p or 0.0)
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


def _emission_matrix(st_i, st_f, t):
    """Sparse SD-space emission matrix D[final, ion] from t[(s_bit, p_bit, q)]."""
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
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(st_f), len(st_i)))


def _d_one_body(H, st, block):
    """3d one-body (cubic h_d + SOC + spin_field) in the cubic bit order."""
    T = cubic_to_spherical_5()
    U2 = np.kron(T, np.eye(2))
    h1 = U2 @ _soc_matrix(block.zeta_d, l=2) @ U2.conj().T
    h1 += np.kron(block.h_d, np.eye(2))
    if getattr(block, "spin_field", 0.0):
        h1 += block.spin_field * np.kron(np.eye(5), np.diag([0.5, -0.5]))
    for i in range(10):
        for j in range(10):
            if abs(h1[i, j]) > 1e-15:
                _embed_one_body(H, st, i, j, h1[i, j])


def _p_soc(H, st, offset, zeta_p):
    """l = 1 SOC matrix embedded at ``offset`` in the (m+1)+3s bit order."""
    soc_p = _soc_matrix(zeta_p, l=1)   # rows 2*(m+1)+s
    for i in range(6):
        for j in range(6):
            if abs(soc_p[i, j]) > 1e-15:
                pi, pj = offset + (i // 2) + 3 * (i % 2), offset + (j // 2) + 3 * (j % 2)
                _embed_one_body(H, st, pi, pj, soc_p[i, j])


def _sticks_from_sectors(st_i, H_i, st_f, H_f, t, temperature_K):
    """Shared emission-stick assembly (Kalpha and Kbeta).

    T = 0: sticks from the lowest ion state only.  temperature_K > 0:
    Boltzmann-weighted sum over all ion eigenstates, i.e. the thermal
    multiplet population of the core-ionized 3d^N shell (the np shell is
    closed in the ion sector, so this is the only thermal degree of freedom).
    Returns (photon_eV, amps) with one entry per (initial, final) pair.
    """
    E_i, V_i = np.linalg.eigh(H_i)
    E_f, V_f = np.linalg.eigh(H_f)
    D = _emission_matrix(st_i, st_f, t)
    A = V_f.conj().T @ (D @ V_i)
    amp = np.abs(A) ** 2
    if temperature_K and temperature_K > 0.0:
        kb_t = 8.617333262e-5 * temperature_K
        w = np.exp(-(E_i - E_i[0]) / kb_t)
        w /= w.sum()
        photon = (E_i[None, :] - E_f[:, None]).ravel()
        return photon, (amp * w[None, :]).ravel()
    return E_i[0] - E_f, amp[:, 0]


def kalpha_sticks(block: BlockParameters, PD: dict, n_d: int, *,
                  U_sp: float, U_sd: float, eps_1s: float = 0.0, eps_2p: float = 0.0,
                  temperature_K: float = 0.0):
    """Kalpha emission sticks: 1s^1 2p^6 3d^N -> 1s^2 2p^5 3d^N + photon.

    Returns (photon_eV, amps): photon energy = E_ion - E_final (positive).
    T = 0 (default): lowest initial state only.  temperature_K > 0: Boltzmann
    average over the ion multiplet (see _sticks_from_sectors).
    """
    st_i, H_i = build_kx_sector(n_d, 1, 6, block=block, PD=PD,
                                U_sp=U_sp, U_sd=U_sd, eps_1s=eps_1s, eps_2p=eps_2p)
    st_f, H_f = build_kx_sector(n_d, 2, 5, block=block, PD=PD,
                                U_sp=U_sp, U_sd=U_sd, eps_1s=eps_1s, eps_2p=eps_2p)
    return _sticks_from_sectors(st_i, H_i, st_f, H_f, emission_dipole(), temperature_K)


def build_kb_sector(n_d: int, n_s: int, n_q: int, *, block: BlockParameters,
                    PD3: dict, zeta_3p: float = 0.0, U_s2p: float = 0.0,
                    U_s3p: float = 0.0, U_2p3p: float = 0.0, U_sd: float = 0.0,
                    eps_1s: float = 0.0, eps_2p: float = 0.0,
                    eps_3p: float = 0.0) -> tuple[list[int], np.ndarray]:
    """Hamiltonian of the Kbeta (n_d, n_s, 2p^6, n_q) sector (eV).

    One-body: 3d block (h_d + zeta_d + spin_field from ``block``), 3p on-site
    eps_3p + SOC ``zeta_3p`` (the Kbeta doublet), 1s eps_1s; monopole core
    shifts U_s3p*n_s per 3p electron, U_s2p*n_s per 2p electron (fixed at 6),
    U_2p3p*6 per 3p electron (2p spectator monopole), U_sd*n_s per d electron.
    Two-body: 3p-3d Slater (PD3), 3d-3d Slater (block).  Declared constants:
    2p-3d and 3p-3p multipoles vanish/are constant for the closed 2p^6 shell
    and the single-term np^5 configuration (see module docstring).
    """
    st = ras_states_kx(n_d, n_s, 6, n_q)
    H = np.zeros((len(st), len(st)), complex)
    maskd = (1 << ND) - 1
    table_dd = interaction_table(coulomb_cubic({"F0": block.F0dd, "F2": block.F2dd,
                                                "F4": block.F4dd}))
    idx = {s: n for n, s in enumerate(st)}
    for n, s in enumerate(st):
        nd = bin(s & maskd).count("1")
        H[n, n] += (eps_1s * n_s + 6.0 * eps_2p + eps_3p * n_q
                    + U_s2p * n_s * 6.0 + U_s3p * n_s * n_q
                    + U_2p3p * 6.0 * n_q + U_sd * n_s * nd)
    # d-d interaction: action table on the lowest 10 bits; core bits spectators
    for n, s in enumerate(st):
        d, rest = s & maskd, s >> ND
        for d2, amp in table_dd[d]:
            H[idx[d2 | (rest << ND)], n] += amp
    # 3p-3d Slater: term list (i in 3p, j in 3d)
    _two_body(H, st, [(i, j, k, l, v) for (i, j, k, l), v in pd_coulomb_kx(PD3, NP3).items()
                      if abs(v) > 1e-12])
    # 3d one-body (cubic h_d + SOC + spin_field)
    _d_one_body(H, st, block)
    # 3p SOC in the (m+1)+3s order
    if zeta_3p:
        _p_soc(H, st, NP3, zeta_3p)
    return st, 0.5 * (H + H.conj().T)


def kbeta_sticks(block: BlockParameters, PD3: dict, n_d: int, *,
                 U_s3p: float, U_sd: float = 0.0, zeta_3p: float = 0.0,
                 U_s2p: float = 0.0, U_2p3p: float = 0.0,
                 eps_1s: float = 0.0, eps_2p: float = 0.0, eps_3p: float = 0.0,
                 temperature_K: float = 0.0):
    """Kbeta emission sticks: 1s^1 2p^6 3p^6 3d^N -> 1s^2 2p^6 3p^5 3d^N + photon.

    Same convention as kalpha_sticks: (photon_eV, |<f|D|i>|^2), with optional
    Boltzmann averaging over the ion multiplet.  The Kbeta' satellite
    structure comes from the 3p-3d exchange/multiplet splitting in the
    3p^5 3d^N final sector.
    """
    st_i, H_i = build_kb_sector(n_d, 1, 6, block=block, PD3=PD3, zeta_3p=zeta_3p,
                                U_s2p=U_s2p, U_s3p=U_s3p, U_2p3p=U_2p3p, U_sd=U_sd,
                                eps_1s=eps_1s, eps_2p=eps_2p, eps_3p=eps_3p)
    st_f, H_f = build_kb_sector(n_d, 2, 5, block=block, PD3=PD3, zeta_3p=zeta_3p,
                                U_s2p=U_s2p, U_s3p=U_s3p, U_2p3p=U_2p3p, U_sd=U_sd,
                                eps_1s=eps_1s, eps_2p=eps_2p, eps_3p=eps_3p)
    return _sticks_from_sectors(st_i, H_i, st_f, H_f, emission_dipole(NP3),
                                temperature_K)
