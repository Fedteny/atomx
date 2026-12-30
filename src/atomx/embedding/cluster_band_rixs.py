"""Cluster-multiplet final states in band RIXS (R5 surpass increment).

exciting/BRIXS resolve RIXS final states as transition-space BSE excitons
(band particle-hole pairs; no local d-d multiplets). This module upgrades the
final-state resolution to **local cluster CI multiplets** while keeping the
photoelectron band-resolved — the "spectator + local multiplet" channel that
band-structure RIXS codes cannot represent::

    |i>   = |g; d^n>                       (cluster ground, filled valence sea)
    |int> = |nu_c; d^n + core hole> + |k>  (absorption: core -> band k)
    |f>   = |mu; d^{n-1}> + |k>            (emission: local d fills core hole)

    A(k, mu; w_in) = p1_k * sum_nu  <mu|D2|nu_c> <nu_c|g>
                                    --------------------------------------
                                    w_in - eps_k - E_nu_c + i*Gamma

    I(w_loss; w_in) = sum_{k,mu} |A(k,mu)|^2
                      * delta(w_loss - (E_mu - E_g) - eps_k)

Physical content
----------------
* Final-state multiplets |mu> carry the full Slater-Condon / ligand-field /
  SOC structure of the d^{n-1} shell (built by the caller, e.g.
  ``charge_transfer_multiplet`` machinery), weighted by the local projection
  of the valence sea — this is the multiplet physics BRIXS's optical BSE
  final states lack.
* The photoelectron keeps its band dispersion eps_k: each multiplet line
  acquires a band recoil, so multiplet excitations *disperse* with the
  spectator momentum.
* The intermediate core-hole propagation |nu_c> keeps ground-state overlap
  <nu_c|g> (sudden approximation): core-hole-induced multiplet mixing
  interferes inside the KH denominator.

Internal gates (verified in tests/test_cluster_band_rixs.py)
------------------------------------------------------------
1. Closure: sum_mu |<mu|d_{i sigma}|g>|^2 == <g|d^+_{i sigma} d_{i sigma}|g>.
2. Sum rule: int d(w_loss) I == sum_k |p1_k|^2 ||D2 G_k g||^2 with
   G_k = [(w_in - eps_k) I - H_c + i*Gamma]^-1, at any w_in (the KH
   resolvent stays on the left of D2^+ D2; no cross-state collapse
   assumed). Verified against the analytic in-grid Lorentzian mass.
3. Multiplet-free limit: U = U' = J = 0, no core-hole perturbation collapses
   the loss spectrum to a single line at eps_k - eps_d (band RIXS reduction).
4. Multi-nu interference: two-state core-hole mixing reproduced by direct
   eigen-sum reference.

Units: all energies in Hartree unless noted; dipole factors carry whatever
units the caller's p1/p2 use (they factorize out of the gates).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SpectatorInputs:
    """Diagonalized cluster pieces for the spectator-multiplet KH amplitude.

    Attributes
    ----------
    evals_c : (n_nu,) float
        Eigenenergies of the d^n + core-hole intermediate Hamiltonian H_c.
    evecs_c : (n_nu, n_nu) complex
        Columns are the |nu_c> eigenstates in the n_electron basis of |g>.
    overlap_g : (n_nu,) complex
        <nu_c|g>: overlap of intermediate eigenstates with the d^n ground
        state (sudden approximation; = evecs_c^dagger @ g).
    dip2_fm : (n_mu, n_nu) complex
        <mu|D2|nu_c> emission-leg matrix elements, mu over d^{n-1}
        multiplet states.
    evals_f : (n_mu,) float
        Multiplet energies E_mu of the d^{n-1} final shell.
    e_g : float
        Ground-state energy E_g of the d^n shell (energy zero of the loss).
    """

    evals_c: np.ndarray
    evecs_c: np.ndarray
    overlap_g: np.ndarray
    dip2_fm: np.ndarray
    evals_f: np.ndarray
    e_g: float


def spectator_amplitudes(
    inp: SpectatorInputs,
    omega_in: complex | float,
    eps_k: np.ndarray,
    p1_k: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """KH amplitudes A[k, mu] at fixed incoming energy.

    Parameters
    ----------
    omega_in : float or complex
        Incoming photon energy (Hartree). Pass ``w + 1j*0`` explicitly; the
        core-hole lifetime broadening ``gamma`` is added inside.
    eps_k : (nk,) float
        Band energies of the spectator photoelectron.
    p1_k : (nk,) complex
        Core -> band absorption dipoles.
    gamma : float
        Core-hole lifetime width (Hartree), enters as ``+ 1j*gamma``.
    """
    omega_in = complex(omega_in)
    # KH denominator per (k, nu): the intermediate state carries the
    # spectator electron's band energy, w_in - eps_k - E_nu_c + i*Gamma.
    denom_kn = (omega_in - eps_k[:, None] - inp.evals_c[None, :]
                + 1j * gamma)                                   # (nk, n_nu)
    w_knu = inp.overlap_g[None, :] / denom_kn                   # (nk, n_nu)
    # M[k, mu] = sum_nu dip2_fm[mu, nu] * overlap[nu] / denom_knu
    # (no conjugation: A = <mu|D2 G|g>, complex dipoles carried explicitly)
    m_kmu = w_knu @ inp.dip2_fm.T                           # (nk, n_mu)
    return p1_k[:, None] * m_kmu


def loss_spectrum(
    amps: np.ndarray,
    inp: SpectatorInputs,
    eps_k: np.ndarray,
    omega_loss: np.ndarray,
    eta_loss: float,
) -> np.ndarray:
    """Broadened RIXS loss spectrum I(w_loss) at fixed incoming energy.

    Lorentzian folding of each (k, mu) line at
    ``w_loss = (E_mu - E_g) + eps_k`` with width ``eta_loss``.
    """
    w_lines = (inp.evals_f[None, :] - inp.e_g) + eps_k[:, None]   # (nk, n_mu)
    weights = np.abs(amps) ** 2
    dw = omega_loss[:, None] - w_lines.ravel()[None, :]
    lor = eta_loss / (np.pi * (dw * dw + eta_loss * eta_loss))
    return lor @ weights.ravel()


def overlap_and_dipoles(
    h_c: np.ndarray,
    g: np.ndarray,
    annihilators: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalize H_c and build (overlap_g, dip2_fm) from raw operators.

    Parameters
    ----------
    h_c : (n, n) complex
        d^n + core-hole Hamiltonian in the same n-electron basis as ``g``.
    g : (n,) complex
        Ground-state eigenvector of the core-hole-free d^n Hamiltonian.
    annihilators : (n_mu, n_final) complex
        Rows are final-state multiplet projectors ``<mu| d_{i sigma}``
        (maps the n-electron space to the (n-1)-electron multiplet space).

    Returns
    -------
    evals_c, overlap_g, dip2_fm, evecs_c
    """
    evals_c, evecs_c = np.linalg.eigh(h_c)
    overlap_g = evecs_c.conj().T @ g
    dip2_fm = annihilators @ evecs_c
    return evals_c, overlap_g, dip2_fm, evecs_c


# --------------------------------------------------------------- production adapter
def ct_spectator_inputs(
    n_d: int,
    initial,
    final,
    *,
    with_ligands: bool | int = False,
    max_ligand_holes: int = 0,
    q_outs: tuple[int, ...] = (-1, 0, 1),
):
    """Assemble ``SpectatorInputs`` from the charge_transfer_multiplet machinery.

    Sectors (electron conservation via ``ras_states``; the band electron is
    explicit, so the intermediate keeps the ground-state d count)::

        ground  st_g = ras_states(n_d,   6, mlh, ligs)   2p^6 3d^n   L^{0..mlh}
        interm  st_c = ras_states(n_d-1, 5, mlh, ligs)   2p^5 3d^n   L^{0..mlh}
        final   st_f = ras_states(n_d-1, 6, mlh, ligs)   2p^6 3d^{n-1} L^{0..mlh}

    The sudden core-hole creation strips one 2p electron without touching the
    d|ligand part; the overlap ``<nu_c|g>`` is therefore the determinant match
    on the core-stripped (d|ligand) keys.  Emission is the powder-incoherent
    sum over ``q_outs`` of ``T_q^+ = c^+_p c_d`` (valence d fills the 2p hole),
    stacked as extra rows of ``dip2_fm`` with ``evals_f`` tiled.

    Parameters
    ----------
    n_d : int
        Ground-state d count.
    initial, final : BlockParameters
        Core-hole-free / core-hole cluster parameters (``final`` carries
        ``pd`` 2p-3d Coulomb terms, ``eps_p``, ``zeta_p`` for the 2p hole).
    q_outs : tuple of int
        Emission spherical components summed incoherently (powder).

    Returns
    -------
    inp : SpectatorInputs
        Rows of ``dip2_fm``/``evals_f`` are tiled per q in ``q_outs``.
    sectors : dict
        ``st_g``, ``st_c``, ``st_f``, ground eigenpair and full initial eigensystem (evals_g, evecs_g).
    """
    from atomx.embedding.charge_transfer_multiplet import (
        NC,
        NS,
        apply_dipole_dagger,
        build_block,
        ras_states,
    )

    st_g = ras_states(n_d, 6, max_ligand_holes, with_ligands)
    st_c = ras_states(n_d - 1, 5, max_ligand_holes, with_ligands)
    st_f = ras_states(n_d - 1, 6, max_ligand_holes, with_ligands)

    h_g = build_block(st_g, initial).toarray()
    e_g_vals, e_g_vecs = np.linalg.eigh(h_g)
    e_g, g = float(e_g_vals[0]), e_g_vecs[:, 0]
    h_c = build_block(st_c, final).toarray()
    evals_c, evecs_c = np.linalg.eigh(h_c)
    h_f = build_block(st_f, initial).toarray()
    evals_f, evecs_f = np.linalg.eigh(h_f)

    # overlap <nu_c|g> by (d|ligand)-key matching with core bits stripped
    lo_mask = (1 << NS) - 1
    hi_mask = (-1) << (NS + NC)
    g_idx = {}
    for j, s in enumerate(st_g):
        g_idx[(s & lo_mask) | (s & hi_mask)] = j
    match = np.array([g_idx[(s & lo_mask) | (s & hi_mask)] for s in st_c])
    overlap_g = evecs_c.conj().T @ g[match]

    nf = len(st_f)
    dip2_fm = np.zeros((len(q_outs) * nf, len(st_c)), dtype=complex)
    for qi, q in enumerate(q_outs):
        for nu in range(len(st_c)):
            out = apply_dipole_dagger(evecs_c[:, nu], st_c, st_f, q)
            dip2_fm[qi * nf:(qi + 1) * nf, nu] = evecs_f.conj().T @ out
    evals_f_stack = np.tile(evals_f, len(q_outs))

    inp = SpectatorInputs(evals_c, evecs_c, overlap_g, dip2_fm, evals_f_stack, e_g)
    sectors = {
        "st_g": st_g, "st_c": st_c, "st_f": st_f,
        "e_g": e_g, "g": g, "h_c": h_c, "h_f": h_f,
        "evals_g": e_g_vals, "evecs_g": e_g_vecs,
        "evals_f": evals_f, "evecs_f": evecs_f,
    }
    return inp, sectors


def core_dipole_source(inp, sectors, band_d, q_in, spin):
    """Incident source [band,nu] for one polarization and spectator spin.

    band_d[k,a] = <k|d_a> including sqrt(k weight) and radial factor,
    in dipole_cubic order. Sum orbital and core-hole paths coherently.
    Different outgoing spectator spins are orthogonal. Uses the ground
    vector selected by ct_spectator_inputs, without thermal averaging.
    """
    from atomx.embedding.charge_transfer_multiplet import _apply_c, dipole_cubic

    if (
        spin not in (0, 1)
        or q_in not in (-1, 0, 1)
        or band_d.ndim != 2
        or band_d.shape[1] != 5
    ):
        raise ValueError("expected five cubic orbitals, spin 0/1 and q=-1,0,1")
    idx = {s: i for i, s in enumerate(sectors["st_c"])}
    source = np.zeros((5, len(idx)), complex)
    for (d, p, q), value in dipole_cubic().items():
        if q != q_in or d % 2 != spin:
            continue
        for state, coef in zip(sectors["st_g"], sectors["g"], strict=True):
            hole, sign = _apply_c(state, p)
            source[d // 2, idx[hole]] += value * sign * coef
    return band_d @ (source @ inp.evecs_c.conj())


def scattering_response(
    inp, omega, eps, source, gamma, projectors, potential, *, order=None
):
    """Return (absorption, KH amplitudes) for separable intermediate scattering.

    Source[k,nu] is the complete absorption amplitude in the free product
    basis. omega is relative to E_g, so use omega+E_g for comparison to
    spectator_amplitudes' absolute denominator. All energies use one unit.
    U[k,a]=<k|a> includes sqrt(k weight) and site phases. U V U† acts
    on the spectator alone, independent of nu. Supply only the *additional*
    perturbation absent from the host bands. The perturbation vanishes in
    the final state. No continuum phase shifts, inelastic self-energy or
    exchange of the spectator with the cluster are inferred.

    order=None solves Dyson in channel space, 0 and 1 return free and
    first Born amplitudes. Truncated absorption need not be positive.
    """
    u, v = np.asarray(projectors), np.asarray(potential)
    eps, source = np.asarray(eps), np.asarray(source)
    if (
        eps.ndim != 1
        or u.ndim != 2
        or len(u) != len(eps)
        or source.shape != (len(eps), len(inp.evals_c))
    ):
        raise ValueError("incompatible spectator, projector or source axes")
    if v.shape != (u.shape[1], u.shape[1]) or not np.allclose(
        v, v.conj().T, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("expected Hermitian scattering potential")
    if order not in (0, 1, None) or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("use order 0, 1 or None and positive gamma")
    if not all(
        np.isfinite(x).all() for x in (eps, u, v, source, omega)
    ) or not np.isrealobj(eps):
        raise ValueError("non-finite inputs or non-real spectator energies")
    # Work by pole: never materialize the dense band or product Hamiltonian.
    psi = np.empty_like(source, dtype=complex)
    eye = np.eye(len(v))
    uh = u.conj().T
    for j, ec in enumerate(inp.evals_c):
        g = 1 / (omega + inp.e_g - ec + 1j * gamma - eps)
        x = g * source[:, j]
        if order != 0:
            rhs = v @ (uh @ x)
            if order is None:
                rhs = np.linalg.solve(eye - v @ (uh @ (g[:, None] * u)), rhs)
            x += g * (u @ rhs)
        psi[:, j] = x
    return -np.vdot(source, psi).imag / np.pi, psi @ inp.dip2_fm.T


def channel_response(inp, omega, eps, coefficients, gamma, projectors, potentials):
    """Yield (label, source index, absorption, amplitudes) for channel sources.

    Same conventions as scattering_response. Source s is U @ coefficients[s].
    Share U†G0 U across sources and (label, order, potential) cases. Avoid
    storing an array of band-resolved amplitudes for every polarization.
    """
    u, c, eps = map(np.asarray, (projectors, coefficients, eps))
    if (
        eps.ndim != 1
        or u.ndim != 2
        or len(u) != len(eps)
        or c.ndim != 3
        or c.shape[1:] != (u.shape[1], len(inp.evals_c))
        or not np.isrealobj(eps)
        or not all(np.isfinite(x).all() for x in (eps, u, c, gamma, omega))
        or gamma <= 0
    ):
        raise ValueError("incompatible channel scattering inputs")
    cases = list(potentials)
    eye = np.eye(u.shape[1])
    for _, order, v in cases:
        if (
            order not in (0, 1, None)
            or v.shape != eye.shape
            or not np.allclose(v, v.conj().T, rtol=1e-12, atol=1e-12)
            or not np.isfinite(v).all()
        ):
            raise ValueError(
                "expected Hermitian scattering potential and order 0, 1 or None"
            )
    g = 1 / (omega + inp.e_g + 1j * gamma - inp.evals_c - eps[:, None])
    uh = u.conj().T
    projected = np.stack([uh @ (row[:, None] * u) for row in g.T])
    rhs = c.transpose(2, 1, 0)
    for label, order, v in cases:
        y = rhs
        if order == 1:
            y = rhs + v @ (projected @ rhs)
        elif order is None:
            y = np.linalg.solve(eye - v @ projected, rhs)
        for i, coef in enumerate(y.transpose(2, 1, 0)):
            psi = g * (u @ coef)
            yield label, i, -np.vdot(u @ c[i], psi).imag / np.pi, psi @ inp.dip2_fm.T
