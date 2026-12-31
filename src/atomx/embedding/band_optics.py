"""Band-structure optics: independent-particle dielectric / loss from PW bands.

exciting-parity module (docs/EXCITING_REPRODUCTION_PLAN_zh.md R2): reproduce
``properties/dielmat`` (IP-RPA epsilon at q->0, no local fields) and the valence
part of ``properties/elnes`` within atomx-native machinery.

Physics (atomic units; Hartree, bohr):
  bare gradient     i p_cv(k) = <c|grad|v> = sum_G c*_c(G) i(G+k) c_v(G)
  (for scalar NC s,p UPF2 add nc_velocity.nonlocal_gradient for i dH/dk)
  IPA dielectric    eps2(w) = (8 pi^2 / V) (1/w^2)
                        sum_k w_k sum_{v occ} sum_{c empty}
                        |e_hat . v_cv|^2 delta(eps_c - eps_v - w)
  Re eps via Kramers-Kronig (principal-value Hilbert transform).
  Loss function     L(w) = -Im[1/eps] = eps2 / (eps1^2 + eps2^2).

Declared approximations (per AGENTS.md "declare coverage at the interface"):
  independent particle only (no e-h BSE, no local fields, no xc kernel);
  q = 0 dipole (long-wavelength) limit; norm-conserving pseudopotential
  valence space; spin-degenerate (nspin 1); constant Lorentzian broadening.

WAVEFUNC binary layout follows write_wfc_pw.cpp (out_wfc_pw=2), documented in
/data/runs/abacus_cu_ch/p6_v3_dipoles.py (validated 2026-12-29); the parser is
reimplemented here so atomx does not depend on run-directory scripts.
"""

from __future__ import annotations

import struct

import numpy as np
from numba import njit

EV_PER_HA = 27.211386245988
BOHR = 0.529177210903


# --------------------------------------------------------------------------
# ABACUS readers
# --------------------------------------------------------------------------
def read_wavefunc(path):
    """Parse one binary WAVEFUNC{ik}.dat -> dict with k, weight, G (signed,
    Cartesian bohr^-1), and a bands array (nbands, ngtot) complex128.

    Layout (Binstream, raw little-endian):
      int32 72, int ikstot+1, int nkstot, double kx ky kz, double wk,
          int ikngtot, int NBANDS, double ecutwfc, double lat0, double tpiba,
          int32 72
      int32 72, 9x double reciprocal lattice, int32 72
      int32 ikngtot*12, ikngtot x (int32 ix, iy, iz), int32 ikngtot*12
      per band: int32 ikngtot*16, ikngtot x (double re, im), int32 same
    G indices are UNSIGNED FFT indices; sign with the FFT grid N of the run.
    """
    with open(path, "rb") as f:
        raw = f.read()
    off = 0

    def i32():
        nonlocal off
        v = struct.unpack_from("<i", raw, off)[0]
        off += 4
        return v

    def f64(n=1):
        nonlocal off
        v = struct.unpack_from(f"<{n}d", raw, off)
        off += 8 * n
        return v if n > 1 else v[0]

    assert i32() == 72
    ikstot1 = i32()
    nkstot = i32()
    kx, ky, kz = f64(3)
    wk = f64()
    ikngtot = i32()
    nbands = i32()
    ecut = f64()
    lat0 = f64()
    tpiba = f64()
    assert i32() == 72
    assert i32() == 72
    rec = np.array(f64(9)).reshape(3, 3)
    assert i32() == 72
    n = i32()
    assert n == ikngtot * 12
    gidx = np.frombuffer(raw[off:off + n], dtype="<i4").reshape(-1, 3).copy()
    off += n
    assert i32() == n
    bands = np.empty((nbands, ikngtot), dtype=np.complex128)
    for ib in range(nbands):
        n = i32()
        assert n == ikngtot * 16, f"band {ib}: marker {n}"
        c = np.frombuffer(raw[off:off + n], dtype="<f8").reshape(-1, 2)
        bands[ib] = c[:, 0] + 1j * c[:, 1]
        off += n
        assert i32() == n
    return dict(ikstot=ikstot1 - 1, nkstot=nkstot, k=np.array([kx, ky, kz]),
                wk=wk, ngtot=ikngtot, nbands=nbands, ecut=ecut, lat0=lat0,
                tpiba=tpiba, rec=rec, gidx=gidx, bands=bands)


def signed_g(gidx, fft_n, rec, tpiba):
    """Unsigned FFT indices -> signed modes -> Cartesian G (bohr^-1)."""
    fft_n = np.asarray(fft_n)
    m = gidx - fft_n * (gidx >= ((fft_n + 1) // 2))
    return m, m @ (rec * tpiba)


def read_eig_occ(path):
    """Parse eig_occ.txt -> (eig_eV, occ) arrays of shape (nkpts, nbands).

    Row format: band-index, energy (eV), occupation, under a
    ``spin=1 k-point=i/N`` header line per k-point.
    """
    blocks = []
    cur = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.split()
            if not s:
                continue
            if s[0].startswith("spin="):
                if cur is not None:
                    blocks.append(cur)
                cur = []
            elif cur is not None and len(s) >= 3 and s[0].lstrip("-").isdigit():
                cur.append((float(s[1]), float(s[2])))
    if cur is not None:
        blocks.append(cur)
    eig = np.array([[e for e, _ in b] for b in blocks])
    occ = np.array([[o for _, o in b] for b in blocks])
    return eig, occ


# --------------------------------------------------------------------------
# IPA dielectric
# --------------------------------------------------------------------------
def velocity_matrix(bands_c, bands_v, gk):
    """Bare gradient i p_cv for one k-point, excluding nonlocal velocity.

    bands_c: (nc, ngtot) complex; bands_v: (nv, ngtot); gk: (ngtot, 3)
    Cartesian G+k in bohr^-1. Returns (nc, nv, 3) complex, a.u.
    """
    return np.einsum("cg,gi,vg->cvi", bands_c.conj(), 1j * gk, bands_v)


def ip_epsilon2(eig_ha, occ, wk, vels, pol, omega_ha, eta_ha,
                volume, spin_deg=2, length_gauge=True, de_floor=0.0):
    """Independent-particle eps2 on a grid (Hartree).

    eig_ha: (nk, nb) eigenvalues (Ha); occ: (nk, nb) 0/2 occupation flags;
    wk: (nk,) irreducible-star weights summing to 1; vels: list over k of
    (nc, nv, 3) velocity matrices between empty and occupied bands;
    pol: (3,) polarization unit vector; volume: cell volume in bohr^3.

    velocity gauge:  eps2 = (4 pi^2 n_spin / V) (1/w^2)
                     sum_k w_k sum_cv |e.v_cv|^2 delta(eps_c - eps_v - w)
    length gauge:    |v_cv|^2/w^2 -> |r_cv|^2 = |v_cv|^2/(eps_c-eps_v)^2,
    which is exactly equivalent on the delta support (v = i de r) and removes
    the 1/w^2 tail amplification of near-degenerate transitions under
    Lorentzian broadening. length_gauge=True is the recommended evaluation.

    de_floor: drop transitions with |eps_c - eps_v| < de_floor (Ha). This is
    the resolution floor of the broadening kernel: structure narrower than
    the kernel is unresolved, and numerically symmetry-broken exact
    degeneracies (|v| ~ 1e-6 residue, de ~ 1e-7) would otherwise inject
    spurious |r|^2 ~ |v|^2/de^2 weight. Callers should set de_floor ~ eta_ha.
    """
    pre = 4.0 * np.pi**2 * (2.0 if spin_deg == 2 else 1.0) / volume
    eps2 = np.zeros_like(omega_ha)
    for ik, w_k in enumerate(wk):
        occ_k = occ[ik] > 0.5
        emp_k = ~occ_k
        v = np.einsum("cvi,i->cv", vels[ik][:, :, :], pol)
        de = eig_ha[ik][emp_k][:, None] - eig_ha[ik][occ_k][None, :]
        wgt = np.abs(v)**2
        if de_floor > 0.0:
            wgt = np.where(np.abs(de) >= de_floor, wgt, 0.0)
        if length_gauge:
            wgt = wgt / np.where(np.abs(de) > 1e-12, de**2, np.inf)
        else:
            wgt = wgt / omega_ha[:, None, None]**2
        # Lorentzian delta: eta/pi / ((w-de)^2 + eta^2)
        lor = (eta_ha / np.pi) / ((omega_ha[:, None, None] - de[None])**2
                                  + eta_ha**2)
        eps2 += w_k * (wgt * lor).sum(axis=(1, 2))
    eps2 = pre * eps2
    return eps2


def kramers_kronig(eps2, omega_ha, eps_inf=1.0):
    """Re eps(omega) = eps_inf + (2/pi) P int w' eps2(w')/(w'^2 - w^2) dw'."""
    eps1 = np.full_like(omega_ha, eps_inf, dtype=float)
    for i, w in enumerate(omega_ha):
        denom = omega_ha**2 - w**2
        integrand = np.divide(omega_ha * eps2, denom, out=np.zeros_like(eps1),
                              where=np.abs(denom) > 1e-12)
        eps1[i] += (2.0 / np.pi) * np.trapezoid(integrand, omega_ha)
    return eps1


def loss_function(eps1, eps2):
    """-Im(1/eps)."""
    return eps2 / (eps1**2 + eps2**2)


def cell_volume(latvec_bohr):
    """Volume of the simulation cell from 3x3 lattice vectors (bohr)."""
    return abs(float(np.linalg.det(np.asarray(latvec_bohr))))


@njit(cache=True, nogil=True)
def _paired_poles(de, strength, omega, eta, volume):
    """Fuse resonant and antiresonant terms with O(nw) output storage."""
    eps = np.empty(omega.size, np.complex128)
    scale = 8 * np.pi / volume
    for i, w in enumerate(omega):
        re = im = 0.0
        b = 2 * eta * w
        for j, gap in enumerate(de):
            # Factor the difference of squares near resonance.
            a = (gap - w) * (gap + w) + eta * eta
            c = strength[j] * gap / (a * a + b * b)
            re += a * c
            im += b * c
        eps[i] = 1 + scale * complex(re, im)
    return eps


def causal_dielectric(transition_ha, strength, omega_ha, eta_ha, volume):
    """Retarded interband dielectric function for one linear polarization.

    Supply positive gaps d (Ha) and nonnegative dipole weights in bohr^2,
    including k weights, spin and occupation differences exactly once.
    For a cubic star average, use the sum of the three Cartesian weights
    divided by three. All arrays are real 1D. For z = omega + i eta the
    response is 1 + (4 pi / volume) sum strength * [1/(d-z) + 1/(d+z)].
    Volume is in bohr^3. No Drude term, local fields or exciton kernel.
    """
    vectors = []
    for raw in (transition_ha, strength, omega_ha):
        a = np.asarray(raw)
        if (a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iuf"
                or not np.isfinite(a).all()):
            raise ValueError("expected finite real nonempty vectors")
        vectors.append(np.ascontiguousarray(a, dtype=np.float64))
    de, weights, omega = vectors
    if de.size != weights.size or np.any(de <= 0) or np.any(weights < 0):
        raise ValueError("require a nonnegative weight for each positive gap")
    for x in (eta_ha, volume):
        if (not np.isscalar(x) or np.asarray(x).dtype.kind not in "iuf"
                or not 0 < x < np.inf):
            raise ValueError("require finite positive broadening and volume")
    return _paired_poles(de, weights, omega, float(eta_ha), float(volume))
