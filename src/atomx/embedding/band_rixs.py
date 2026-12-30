"""Kramers-Heisenberg RIXS in transition space (BRIXS-equivalent machinery).

Reproduction target: exciting/BRIXS ``rixs_pathway`` + ``rixs_oscstr``
(Vorwerk et al., https://github.com/exciting/BRIXS). The Kramers-Heisenberg
amplitude for a final valence exciton ``nu`` at incoming photon energy
``omega`` is assembled from transition-space BSE eigenstates::

    t1(l)    = sum_t  A_core(t, l) * conj( <c_t| e1.p |v_t> )        (absorption)
    t2(n, l) = sum_t' A_opt(t', n) * prod(t', l)                     (emission leg)
    prod(t'=(j,i_o,k), l)
             = sum_{i_c} conj(A_core(j, i_c, k, l))
                       * <i_o| e2.p | i_c>        (core-hole contraction)
    osc(n; w) = sum_l t2(n, l) * t1(l) * ( -1 / (E_l*27.211 - w + i*broad) )

Conventions follow the BRIXS source exactly (plain transposes, the specific
conjugation pattern above, band labels offset by each calculation's own
``lo``/``lu``, and the Hartree->eV constant 27.211). The BSE eigenstates are
INPUTS to this module (here: exciting's frozen ``core_output.h5`` /
``optical_output.h5`` + ``pmat.h5``); producing them from first principles
(ABACUS bands + atomx BSE solver) is a separate increment.

Index conventions
-----------------
All public functions take 0-based numpy arrays. Band and k labels inside the
files are 1-based and converted at the parsing boundary; the label arithmetic
(``i + lo - 1`` etc.) mirrors the Fortran literally so the mapping stays
auditable against the BRIXS source.

``koulims`` rows are ``[lu, uu, lo, uo]`` per k-point (conduction then
valence limits). ``smap`` rows are ``(j_conduction, i_valence, k)`` absolute
1-based labels, one row per transition-space row t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Hartree -> eV constant as literally used in BRIXS rixs_oscstr.F90
# (NOT the CODATA value; kept for bit-level reproduction of the frozen data).
HA_TO_EV_BRIXS = 27.211

_BSE_GROUP = "eigvec-singlet-TDA-BAR-full/0001"


@dataclass
class BseStates:
    """Transition-space BSE eigenstates for one calculation (core or optical).

    Attributes
    ----------
    koulims : (nk, 4) int, rows [lu, uu, lo, uo] (1-based band labels)
    smap : (nt, 3) int, rows (j_cond, i_val, k) (1-based labels)
    evals : (nexc,) float, excitation energies in Hartree
    eigvecs : (nt, nexc) complex, eigenvector columns
    """

    koulims: np.ndarray
    smap: np.ndarray
    evals: np.ndarray
    eigvecs: np.ndarray

    @property
    def nk(self) -> int:
        return self.koulims.shape[0]

    @property
    def lu(self) -> int:
        return int(self.koulims[0, 0])

    @property
    def uu(self) -> int:
        return int(self.koulims[0, 1])

    @property
    def lo(self) -> int:
        return int(self.koulims[0, 2])

    @property
    def uo(self) -> int:
        return int(self.koulims[0, 3])

    @property
    def nu(self) -> int:
        return self.uu - self.lu + 1

    @property
    def no(self) -> int:
        return self.uo - self.lo + 1

    @property
    def nk0(self) -> int:
        return int(self.smap[0, 2])

    def ismap(self) -> np.ndarray:
        """Inverse smap: ismap[j-lu, i-lo, k-nk0] = t (0-based), as in
        BRIXS get_ismap."""
        ism = np.zeros((self.nu, self.no, self.nk), dtype=np.int64)
        for t in range(self.smap.shape[0]):
            j, i, k = (int(x) for x in self.smap[t])
            ism[j - self.lu, i - self.lo, k - self.nk0] = t
        return ism


def bse_states_from_h5(path, nexc: int) -> BseStates:
    """Read BSE eigenstates from an exciting brixshdf5 core/optical output."""
    import h5py

    with h5py.File(path, "r") as f:
        p = f"{_BSE_GROUP}/parameters"
        koulims = np.asarray(f[f"{p}/koulims"], dtype=np.int64)  # (nk, 4)
        smap = np.asarray(f[f"{p}/smap"], dtype=np.int64)  # (nt, 3)
        evals = np.asarray(f[f"{_BSE_GROUP}/evals"], dtype=np.float64)[:nexc]
        nt = smap.shape[0]
        eig = np.empty((nt, nexc), dtype=np.complex128)
        rvec = f[f"{_BSE_GROUP}/rvec"]
        for lam in range(nexc):
            raw = np.asarray(rvec[f"{lam + 1:08d}"], dtype=np.float64)
            # Fortran wrote (2, nt): h5py displays (nt, 2)
            eig[:, lam] = raw[:, 0] + 1j * raw[:, 1]
    states = BseStates(koulims, smap, evals, eig)
    if smap.shape[0] != states.nu * states.no * states.nk:
        raise NotImplementedError(
            "per-k BSE windows with non-rectangular transition space "
            "are not supported (BRIXS full-window case only)"
        )
    return states


def pmat_from_h5(path) -> dict[int, np.ndarray]:
    """Read momentum matrices: pmat[k] is (3, nb_a, nb_b) complex with ABSOLUTE
    1-based band labels minus 1 on both band axes, i.e.
    ``pmat[k][p, a-1, b-1] = <b| p_p |a>`` in the BRIXS convention
    (a = 'from' band label, b = 'to' band label)."""
    import h5py

    out: dict[int, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        for kname in f["/pmat"]:
            raw = np.asarray(f[f"/pmat/{kname}/pmat"], dtype=np.float64)
            # Fortran wrote (2, 3, 2, nb): h5py displays (nb, 2, 3, 2);
            # complex pair is the trailing dim, pol is axis 2 of the h5py view.
            c = raw[..., 0] + 1j * raw[..., 1]  # (nb, 2, 3)
            out[int(kname)] = np.transpose(c, (2, 1, 0))  # (3, 2, nb)
    return out


def _window_vec(pmat_k: np.ndarray, lo: int, uo: int, lu: int, uu: int,
                pol: np.ndarray, conjugate: bool) -> np.ndarray:
    """Dipole contraction over one k-point window.

    Returns (no, nu) array M[i_rel, j_rel]:
      conjugate=True : M[i, j] = sum_p conj(P[p, i+lo-1, j+lu-1]) * pol[p]
      conjugate=False: M[i, j] = sum_p      P[p, i+lo-1, j+lu-1]  * pol[p]
    """
    blk = pmat_k[:, lo - 1:uo, lu - 1:uu]  # (3, no, nu)
    if conjugate:
        return np.einsum("pij,p->ij", blk.conj(), pol)
    return np.einsum("pij,p->ij", blk, pol)


def kh_t1(core: BseStates, pmat: dict[int, np.ndarray],
          pol_in: np.ndarray) -> np.ndarray:
    """Absorption vertex t1(lam) = sum_t A_core(t, lam) * <v_t|e1.p|c_t>.

    Plain transpose contraction (BRIXS zgemm 'T'), i.e. NO extra conjugation
    of A_core beyond the one inside the dipole element."""
    pol = np.asarray(pol_in, dtype=np.float64)
    ism = core.ismap()
    t_vec = np.zeros(core.smap.shape[0], dtype=np.complex128)
    for k in range(core.nk0, core.nk0 + core.nk):
        m = _window_vec(pmat[k], core.lo, core.uo, core.lu, core.uu,
                        pol, conjugate=True)  # (no, nu)
        t_vec[ism[:, :, k - core.nk0]] = m.T
    return core.eigvecs.T @ t_vec  # (nstatc,)


def kh_t2(core: BseStates, optical: BseStates,
          pmat: dict[int, np.ndarray], pol_out: np.ndarray) -> np.ndarray:
    """Emission-leg matrix t2(n, lam).

    prod((j,i_o,k), lam) = sum_{i_c} conj(A_core(j, i_c, k, lam))
                                 * <i_o| e2.p | i_c>
    with the core conduction offset aligned to the optical one by window
    index (BRIXS pads with zeros / truncates when the windows differ)."""
    pol = np.asarray(pol_out, dtype=np.float64)
    ism_c = core.ismap()
    ism_o = optical.ismap()
    nstatc = core.eigvecs.shape[1]

    # prod_prime[j_c, i_o, k, lam]
    prod = np.zeros((core.nu, optical.no, core.nk, nstatc), dtype=np.complex128)
    for k in range(core.nk0, core.nk0 + core.nk):
        # tprime[i_c, j_o] = <j_o + lo_o - 1 | e2.p | i_c + lo_c - 1>
        # BRIXS koulims_comb: (lo, uo) from optical, (lo, uo) of valence from
        # core; here expressed with absolute labels of each calculation.
        m = _window_vec(pmat[k], core.lo, core.uo, optical.lo, optical.uo,
                        pol, conjugate=False)  # (core.no, optical.no)
        sub = ism_c[:, :, k - core.nk0]  # (nu, no) transition rows
        a4 = core.eigvecs[sub.ravel(), :].reshape(core.nu, core.no, nstatc)
        prod[:, :, k - core.nk0, :] = np.einsum(
            "jil,ik->jkl", a4.conj(), m)

    # align core conduction window onto optical conduction window by offset
    nmin = min(core.nu, optical.nu)
    prod_matrix = np.zeros((optical.nu, optical.no, core.nk, nstatc),
                           dtype=np.complex128)
    prod_matrix[:nmin] = prod[:nmin]

    pv = np.zeros((optical.smap.shape[0], nstatc), dtype=np.complex128)
    for k in range(core.nk0, core.nk0 + core.nk):
        idx = ism_o[:, :, k - optical.nk0]
        pv[idx, :] = prod_matrix[:, :, k - core.nk0, :].reshape(
            idx.shape + (nstatc,))
    return optical.eigvecs.T @ pv  # (nstato, nstatc)


def osc_strength(t1: np.ndarray, t2: np.ndarray, evals_core_ha: np.ndarray,
                 omega_ev: float, broad_ev: float) -> np.ndarray:
    """RIXS oscillator strength osc(nu) at one incoming energy.

    osc = t2 @ ( t1 * (-1) / (E_lam*HA_TO_EV_BRIXS - omega + i*broad) )
    """
    denom = evals_core_ha * HA_TO_EV_BRIXS - omega_ev + 1j * broad_ev
    return t2 @ (t1 * (-1.0 / denom))


def load_brixs_inputs(core_h5, optical_h5, pmat_h5, nstatc: int,
                      nstato: int):
    """Convenience loader returning (core, optical, pmat) for the frozen
    BRIXS test layout."""
    core = bse_states_from_h5(core_h5, nstatc)
    optical = bse_states_from_h5(optical_h5, nstato)
    pm = pmat_from_h5(pmat_h5)
    return core, optical, pm
