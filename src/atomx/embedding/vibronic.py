"""Vibronic (vibration-resolved) RIXS for molecular / liquid-phase spectra.

New physics relative to the solid cluster machinery (core_spectra): the
nuclear degrees of freedom.  Each electronic surface involved in the
Kramers-Heisenberg sum carries its own equilibrium displacement along a
normal mode, giving Franck-Condon vibrational sidebands that dominate
molecular RIXS (e.g. soft-X-ray K-edge spectra of small molecules and
metal L-edge spectra of complexes), and that get washed out by solvent
inhomogeneous broadening in the liquid phase.

Model
    Three displaced harmonic oscillators, one per electronic surface,
    SAME frequency omega per normal mode (parallel / no Duschinsky):
      ground (g):    E_g = 0,            displacement 0      (reference)
      core-hole (c): electronic E_c,     displacement lambda_c
      final (f):     electronic E_f,     displacement lambda_f
    Dimensionless displacements alpha; Huang-Rhys S = |alpha|^2.
    Overlaps use the displacement-operator closed form (Cahill-Glauber):
      <n|D(alpha)|m> = sqrt(m!/n!) alpha^{n-m} e^{-|a|^2/2} L_m^{n-m}(|a|^2)  n>=m
      <n|D(alpha)|m> = sqrt(n!/m!) (-a*)^{m-n} e^{-|a|^2/2} L_n^{m-n}(|a|^2)  n<m
    From surface a to surface b with real parallel displacements:
      <v_b|v_a> = <v_b|D(alpha_a - alpha_b)|v_a>  (phase-free for real alpha).

Kramers-Heisenberg (T = 0, ground vibronic state v_g = 0):
      M(v_f; w_in) = sum_v  <v_f|v_c> <v_c|0_g> / (w_in - E_c - v w_c + i Gamma_c)
    sticks at w_out = w_in - E_f - v_f w_f, weight |M|^2.

Amplitude methods retain the full vibrational basis. Only positive w_out
contributes to emission spectra. All energies in eV, Gamma_c a half width
at half maximum. Parallel-mode
overlaps use a common oscillator length. For changed oscillator lengths
use the Duschinsky transform with dimensionless coordinates. The complex
displacement generalization retains the Weyl composition phase.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import eval_genlaguerre, gammainc, gammaln, xlogy


# --------------------------------------------------------------- FC matrix --
def _cutoff(n):
    if not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("vibrational cutoff must be a nonnegative integer")
    return int(n)


def _fc_elements(n, m, alpha):
    low, high = np.minimum(n, m), np.maximum(n, m)
    if not np.isfinite(alpha):
        raise ValueError("nonfinite displacement")
    if alpha == 0:
        return np.asarray(n == m, dtype=complex)
    a = abs(alpha)
    k = high - low
    scale = np.exp(0.5 * (gammaln(low + 1) - gammaln(high + 1) - a * a) + k * np.log(a))
    phase = np.where(n >= m, alpha / a, -np.conj(alpha) / a) ** k
    result = scale * phase * eval_genlaguerre(low, k, a * a)
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("nonfinite displacement element")
    return result


def _fc_block(alpha, nf, ni):
    """Rectangular overlap, rows in the destination oscillator basis."""
    n, m = np.ogrid[: _cutoff(nf) + 1, : _cutoff(ni) + 1]
    return _fc_elements(n, m, alpha)


def displaced_overlap(n: int, m: int, alpha: complex) -> complex:
    """<n|D(alpha)|m> (associated-Laguerre closed form)."""
    return complex(_fc_elements(_cutoff(n), _cutoff(m), alpha))


def fc_matrix(alpha: complex, nmax: int) -> np.ndarray:
    """T[n,m] = <n|D(alpha)|m>, n,m = 0..nmax."""
    return _fc_block(alpha, nmax, nmax)


def poisson_fc(S: float, vmax: int) -> np.ndarray:
    """Ground-state displacement probabilities (no tail renormalization)."""
    if not np.isfinite(S) or S < 0:
        raise ValueError("invalid Huang-Rhys factor")
    v = np.arange(_cutoff(vmax) + 1)
    return np.exp(-S + xlogy(v, S) - gammaln(v + 1))


def nmax_for(S: float, tol: float = 1e-14) -> int:
    """Conservative ground-state Poisson cutoff. Check excited tails separately."""
    if not (0 < tol < 1 and np.isfinite(S) and S >= 0):
        raise ValueError("require S >= 0 and 0 < tol < 1")
    n = int(math.ceil(S + 12 * math.sqrt(S + 1) + 8))
    while gammainc(n + 1, S) > tol:
        n += max(4, n // 4)
    return n


def parallel_overlaps(lam_c, lam_f, nmax_c=None, vmax_f=None):
    """Return <v_c|0_g> and <v_f|v_c> for two displaced oscillators.

    Use D(-lam_f)D(lam_c) on emission and D(-lam_c) on absorption.
    Explicit cutoffs are independent and inclusive.
    """
    if nmax_c is None:
        nmax_c = nmax_for(abs(lam_c) ** 2)
    if vmax_f is None:
        vmax_f = nmax_for(max(abs(lam_f), abs(lam_c) + abs(lam_c - lam_f)) ** 2)
    phase = np.exp(1j * np.imag(np.conj(lam_f) * lam_c))
    return (
        _fc_block(-lam_c, nmax_c, 0)[:, 0],
        phase * _fc_block(lam_c - lam_f, vmax_f, nmax_c),
    )


def vibronic_kernel(detuning, gamma, energies_c, absorption, emission):
    """Coherent Condon KH amplitudes for arbitrary vibrational overlaps.

    detuning = w_in + E_g - E_c (eV, arbitrary shape), gamma is HWHM.
    energies_c are vibrational excitation energies above v=0.
    absorption[c] = <c|0_g>, emission[f,c] = <f|c>.
    Returns shape (*detuning.shape, n_final). No implicit normalization.
    """
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a positive HWHM")
    if not np.isrealobj(energies_c) or not np.isrealobj(detuning):
        raise ValueError("vibrational energies and detuning must be real")
    ec = np.asarray(energies_c, float)
    a, b = np.asarray(absorption), np.asarray(emission)
    if ec.ndim != 1 or a.shape != ec.shape or b.ndim != 2 or b.shape[1] != len(ec):
        raise ValueError("incompatible vibrational basis sizes")
    if not all(np.all(np.isfinite(x)) for x in (ec, a, b, detuning)):
        raise ValueError("nonfinite vibration or detuning input")
    denom = np.asarray(detuning, float)[..., None] - ec + 1j * gamma
    return (a / denom) @ b.T


def kh_amplitudes(
    w_in: float,
    E_c: float,
    lam_c: complex,
    w_c: float,
    Gamma_c: float,
    E_f: float,
    lam_f: complex,
    w_f: float,
    nmax_c: int | None = None,
    vmax_f: int | None = None,
):
    """Return v_f and KH amplitudes. Sticks have loss E_f + v_f*w_f."""
    if w_c <= 0 or w_f <= 0:
        raise ValueError("vibrational energies must be positive")
    a, b = parallel_overlaps(lam_c, lam_f, nmax_c, vmax_f)
    amp = vibronic_kernel(
        np.asarray(w_in) - E_c, Gamma_c, np.arange(len(a)) * w_c, a, b
    )
    return np.arange(len(b)), amp


def rixs_map(
    w_in_grid, E_c, lam_c, w_c, Gamma_c, E_f, lam_f, w_f, nmax_c=None, vmax_f=None
):
    """Rows (w_in, w_out, weight) per incident energy and final vibration.

    Kinematically closed rows (w_out <= 0) remain in order with zero weight.
    """
    wi = np.atleast_1d(w_in_grid)
    vf, amp = kh_amplitudes(
        wi, E_c, lam_c, w_c, Gamma_c, E_f, lam_f, w_f, nmax_c, vmax_f
    )
    wo = wi[:, None] - E_f - vf * w_f
    return np.stack(
        [
            np.broadcast_to(wi[:, None], wo.shape),
            wo,
            np.where(wo > 0, abs(amp) ** 2, 0.0),
        ],
        axis=-1,
    ).reshape(-1, 3)


# -------------------------------------------------------------- broadening --
def gaussian_broaden(
    sticks: np.ndarray,
    w_in_ax: np.ndarray,
    w_out_ax: np.ndarray,
    sig_in: float,
    sig_out: float,
) -> np.ndarray:
    """Convolve (w_in, w_out, weight) sticks with a normalized 2D Gaussian
    of widths (sig_in, sig_out) -> intensity map I[i_in, j_out].
    Continuous, infinite-domain integral equals the sum of weights."""
    if sig_in <= 0 or sig_out <= 0:
        raise ValueError("Gaussian standard deviations must be positive")
    wi = sticks[:, 0]
    wo = sticks[:, 1]
    wt = sticks[:, 2]
    gi = np.exp(-0.5 * ((wi[:, None] - w_in_ax[None, :]) / sig_in) ** 2)
    go = np.exp(-0.5 * ((wo[:, None] - w_out_ax[None, :]) / sig_out) ** 2)
    return (gi * wt[:, None]).T @ go / (2.0 * np.pi * sig_in * sig_out)


# --------------------------------------------------------- multimode (N) ----
def kh_amplitudes_multimode(
    w_in: float, E_c: float, lam_c, w_c, Gamma_c: float, lam_f=None, w_f=None, nmax=None
):
    """N-mode Kramers-Heisenberg amplitudes, parallel surfaces (no
    Duschinsky).  lam_c / lam_f: (nmodes,) complex displacements; w_c /
    w_f: (nmodes,) vibrational energies.  lam_f defaults to lam_c, w_f to
    w_c (emission into the same modes). Specify explicit product-space
    cutoffs for 4 or more modes. State count is prod(nmax+1).

    M[v_f] = sum_{v_c} prod_m Tfc_m[v_fm, v_cm] a0_m[v_cm]
             / (w_in - E_c - sum_m v_cm w_cm + i Gamma_c)

    Returns (vf_idx, M): vf_idx (nvprod, nmodes) the final-state quantum
    numbers per amplitude; M (nvprod,) complex.  The stick for row r sits
    at w_out = w_in - E_f - sum_m vf_idx[r, m] * w_f[m]  (E_f supplied by
    the caller when placing sticks).
    """
    lam_c = np.atleast_1d(np.asarray(lam_c, dtype=complex))
    nm = len(lam_c)
    w_c = np.broadcast_to(np.atleast_1d(np.asarray(w_c, float)), (nm,))
    if lam_f is None:
        lam_f = lam_c
    if w_f is None:
        w_f = w_c
    lam_f = np.broadcast_to(np.atleast_1d(np.asarray(lam_f, complex)), (nm,))
    w_f = np.broadcast_to(np.atleast_1d(np.asarray(w_f, float)), (nm,))
    if nmax is None and nm > 3:
        raise ValueError("provide explicit product-space cutoffs for 4 or more modes")
    if nmax is None:
        nmax = [
            nmax_for(float(s)) for s in (np.abs(lam_c) + np.abs(lam_c - lam_f)) ** 2
        ]
    nmax = list(np.broadcast_to(np.atleast_1d(nmax), (nm,)))
    if Gamma_c <= 0 or np.any(w_c <= 0) or np.any(w_f <= 0):
        raise ValueError("energies and gamma must be positive")
    nmax = [_cutoff(n) for n in nmax]
    grids = np.indices([n + 1 for n in nmax], dtype=int)  # (nm, n0+1, ...)
    vshape = grids.shape[1:]
    vf_idx = grids.reshape(nm, -1).T  # (nvprod, nm)
    nvprod = vf_idx.shape[0]
    denom = w_in - E_c - vf_idx @ w_c + 1j * Gamma_c  # reuse grid for vc
    legs = [parallel_overlaps(lam_c[m], lam_f[m], nmax[m], nmax[m]) for m in range(nm)]
    d = np.ones(nvprod, dtype=complex)
    for m in range(nm):
        d *= legs[m][0][vf_idx[:, m]]
    d = (d / denom).reshape(vshape)
    for m in range(nm):  # sequential contraction
        Tfc = legs[m][1]
        d = np.tensordot(Tfc, d, axes=(1, m))  # new mode-m axis comes out at 0
        if m > 0:
            d = np.moveaxis(d, 0, m)  # restore canonical (0..nm-1) order
    return vf_idx, d.reshape(-1)


# ------------------------------------------------------- Duschinsky mixing --
def fc_duschinsky(J, delta, nmax_f, nmax_i=None, n_gh=None):
    """Franck-Condon block <v_f|v_i> between two N-mode surfaces whose
    dimensionless normal coordinates are related by the Duschinsky
    transform

        q_f = J q_i + delta          (J: (N, N), delta: (N,))

    (identical atomic masses; the frequency scaling is absorbed into J and
    delta).  Computed by Gauss-Hermite quadrature — for polynomial degree
    sum_k v_ik + sum_a v_fa <= 2 n_gh - 1 the result is EXACT, which makes this
    path an independent numerical anchor for recursion-based FC codes.

    Dense output size is the product of both retained basis sizes.
    The quadrature has n_gh**N nodes. Specify cutoffs explicitly for
    more than two modes and check the storage and work first.

    nmax_f / nmax_i: per-mode truncations (length-N lists; nmax_i defaults
    to nmax_f).  Returns (vf_idx, vi_idx, M): index grids (nvprod, N) and
    M[r, s] = <v_f(r)|v_i(s)> with the product-state ordering used by
    kh_amplitudes_multimode.
    """
    from scipy.special import eval_hermite

    J = np.asarray(J, dtype=float)
    delta = np.asarray(delta, dtype=float)
    if J.ndim != 2 or not J.size:
        raise ValueError("expected a nonsingular coordinate transform")
    N = J.shape[0]
    if J.shape != (N, N) or delta.shape != (N,):
        raise ValueError("J must be (N,N), delta (N,)")
    nmax_f = list(np.broadcast_to(np.atleast_1d(nmax_f), (N,)))
    nmax_i = (
        nmax_f if nmax_i is None else list(np.broadcast_to(np.atleast_1d(nmax_i), (N,)))
    )

    nmax_i = [_cutoff(n) for n in nmax_i]
    nmax_f = [_cutoff(n) for n in nmax_f]
    sign, logdet = np.linalg.slogdet(J)
    if not sign or not np.isfinite(logdet):
        raise ValueError("singular Duschinsky transform")
    # x = xs + sqrt(2) L^{-T} u, where LL^T=I+J^T J.
    # The final wave function contributes sqrt(abs(det J)).
    A = np.eye(N) + J.T @ J
    L = np.linalg.cholesky(A)
    xs = -np.linalg.solve(A, J.T @ delta)
    ys = J @ xs + delta
    pref = np.exp(
        0.5 * (N * np.log(2) + logdet - xs @ xs - ys @ ys) - np.log(np.diag(L)).sum()
    )
    if n_gh is None:
        n_gh = (sum(nmax_i) + sum(nmax_f)) // 2 + 1
    if _cutoff(n_gh) * 2 <= sum(nmax_i) + sum(nmax_f):
        raise ValueError(
            "quadrature order cannot integrate the requested basis exactly"
        )
    u, w = np.polynomial.hermite.hermgauss(n_gh)
    vf = np.indices([n + 1 for n in nmax_f]).reshape(N, -1).T
    vi = np.indices([n + 1 for n in nmax_i]).reshape(N, -1).T

    def basis(x, indices):
        out = np.ones((x.shape[1], len(indices)))
        for row, q in zip(x, indices.T, strict=True):
            levels = np.arange(q.max() + 1)[:, None]
            h = eval_hermite(levels, row) * np.exp(
                -0.5 * (levels * np.log(2) + gammaln(levels + 1) + 0.5 * np.log(np.pi))
            )
            out *= h[q].T
        return out

    # Block the quadrature and contract the grid with GEMM. Never materialize
    # the (n_gh**N, n_final, n_initial) array.
    result = np.zeros((len(vf), len(vi)))
    block = max(1, 1_000_000 // (len(vi) + len(vf)))
    for lo in range(0, n_gh**N, block):
        idx = np.array(
            np.unravel_index(np.arange(lo, min(lo + block, n_gh**N)), (n_gh,) * N)
        )
        x = xs[:, None] + np.linalg.solve(L.T, np.sqrt(2) * u[idx])
        y = J @ x + delta[:, None]
        result += basis(y, vf).T @ (w[idx].prod(axis=0)[:, None] * basis(x, vi))
    return vf, vi, pref * result


def kh_amplitudes_duschinsky(
    w_in: float,
    E_c: float,
    J_c,
    delta_c,
    w_c,
    Gamma_c: float,
    J_f,
    delta_f,
    w_f,
    nmax_c=None,
    nmax_f=None,
):
    """Kramers-Heisenberg amplitudes with Duschinsky mixing on both legs.

    Ground surface = reference normal coordinates.  Core-hole surface:
    q_c = J_c q_g + delta_c; final surface: q_f = J_f q_g + delta_f.
    The f-c leg is composed internally in the fc_duschinsky bra/ket
    convention (F == fc_matrix(d_fc / sqrt(2)) at J_fc = I):
    d_fc = delta_f - J_f J_c^-1 delta_c,  J_fc = J_f J_c^-1.
    For a surface centered at real lam_s, delta_s = -sqrt(2)*lam_s
    when J_s = I. Zero point changes belong in E_c and E_f.

    Independent inclusive nmax_c and nmax_f are required. Displacement
    alone cannot bound a squeezed oscillator or a resonantly selected
    intermediate state. Verify convergence in both spaces.
    Returns (vf_idx, M): sticks at w_out = w_in - E_f - vf_idx @ w_f.
    """
    J_c = np.asarray(J_c, float)
    delta_c = np.asarray(delta_c, float)
    w_c = np.asarray(w_c, float)
    J_f = np.asarray(J_f, float)
    delta_f = np.asarray(delta_f, float)
    w_f = np.asarray(w_f, float)
    if J_c.ndim != 2 or J_f.shape != J_c.shape or J_c.shape[0] != J_c.shape[1]:
        raise ValueError("both coordinate transforms must be square and equal in size")
    N = J_c.shape[0]
    if nmax_c is None or nmax_f is None:
        raise ValueError("specify independent Duschinsky cutoffs nmax_c and nmax_f")
    if delta_c.shape != (N,) or delta_f.shape != (N,):
        raise ValueError("one displacement per mode on each surface required")
    if np.any(w_c <= 0) or np.any(w_f <= 0) or w_c.shape != (N,) or w_f.shape != (N,):
        raise ValueError("one positive energy per vibrational mode required")
    J_fc = np.linalg.solve(J_c.T, J_f.T).T
    d_fc = delta_f - J_fc @ delta_c
    # <v_c|0_g>: column v_i = 0 only
    _, _, C = fc_duschinsky(J_c, delta_c, nmax_c, [0] * N)
    c0 = C[:, 0]
    # <v_f|v_c>
    vf_idx, vfc, F = fc_duschinsky(J_fc, d_fc, nmax_f, nmax_c)
    return vf_idx, vibronic_kernel(np.asarray(w_in) - E_c, Gamma_c, vfc @ w_c, c0, F)


# ------------------------------------------- vibronic x electronic coupling --
def dress_rixs_1mode(
    E,
    Ve,
    states,
    t_dip,
    omega_in,
    gamma,
    lam_c: complex,
    w_c: float,
    lam_f: complex,
    w_f: float,
    ns=None,
    q_in: int = 0,
    q_out: int = 0,
    nmax_c=None,
    vmax_f=None,
):
    """Vibronic dressing of an electronic cluster KH-RIXS calculation.

    Condon approximation, one normal mode, T = 0.  Every intermediate
    electronic state n shares the core-hole displacement lam_c; every
    final electronic state f shares lam_f.  Coherence over intermediate
    states is kept exactly (the electronic KH sum sits inside the
    vibronic one):

        M[f, v_f] = sum_n <f|T+|n> <n|T|g>
                    * sum_v <v_f|v><v|0> / (w_in - dE_n - v w_c + i gamma)

    Returns (w_loss_f, M): w_loss_f (n_f,) the electronic final-state loss
    energies (v_f = 0 positions); M (n_f, vmax_f+1) complex amplitudes.
    Sticks at w_loss_f[f] + v_f * w_f with weight |M[f, v_f]|^2.
    """
    import atomx.embedding.core_spectra as cs

    g = cs.ground_p6(E, Ve, states, ns=ns)
    Ti = cs._one_body_matrix(
        E, Ve, states, [(d, p, v) for (d, p, qq), v in t_dip.items() if qq == q_in]
    )
    To = cs._one_body_matrix(
        E, Ve, states, [(d, p, v) for (d, p, qq), v in t_dip.items() if qq == q_out]
    )
    Tog = To.conj().T
    c = Tog * Ti[:, g][None, :]  # c[f, n]
    dE_n = E - E[g]
    _, D = kh_amplitudes(
        omega_in, dE_n, lam_c, w_c, gamma, 0, lam_f, w_f, nmax_c, vmax_f
    )
    return dE_n, c @ D


def _morse_recurrence(log_y, beta, d, v):
    """Normalized Morse states via orthogonal polynomials in z = 1/y.

    After factoring out the ground state, z**n L_n^(d-2n-1)(1/z) is
    degree n with positive leading coefficient and weight y**(d-2) exp(-y)
    in dy. The subleading/leading ratio is -n/(d-2n). Its first difference
    and successive monic norm ratios give the Jacobi coefficients below.
    """
    if not (np.isfinite(d) and np.isfinite(beta) and beta > 0):
        raise FloatingPointError("nonfinite Morse scale")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        log_ground = 0.5 * (
            np.log(beta) - gammaln(d - 1) + (d - 1) * log_y - np.exp(log_y)
        )
        if np.any(log_ground < np.log(np.finfo(float).tiny)):
            # Once the seed underflows, higher bound states may be lost even
            # where they are sizable. Use direct evaluation on those grids.
            raise FloatingPointError("Morse recurrence seed underflows, use laguerre")
        psi = np.empty((v.size, log_y.size))
        psi[0] = np.exp(log_ground)
        q = d - 2 * v
        diagonal = d / (q[:-1] * q[1:])
        side = np.sqrt(v * (d - v) / ((q - 1) * (q + 1))) / q
        z = np.exp(-log_y)
        previous = 0.0
        for n, a in enumerate(diagonal):
            psi[n + 1] = ((z - a) * psi[n] - side[n] * previous) / side[n + 1]
            previous = psi[n]
    return psi


def morse_bound_states(
    r_angstrom, reduced_mass_u, r_e, omega_e, omega_ex_e, vmax, *, method="laguerre"
):
    """Diatomic Morse bound-state energies (eV) and real wave functions.

    Inputs are R grid and equilibrium radius in angstrom, reduced mass in
    unified atomic mass units, positive harmonic and anharmonic energies
    in eV and inclusive vibrational cutoff. Return excitation energies
    relative to v=0 and wave functions of shape (vmax+1, len(R)) in
    angstrom**(-1/2). The analytic normalization is on the full Morse line.
    No grid-dependent renormalization or extension to unbound v.
    The default "laguerre" evaluates each state directly. "recurrence"
    generates all orders in linear work per node and raises FloatingPointError
    if the ground state falls below the normal float64 range on the grid.
    """
    from scipy.constants import atomic_mass, electron_volt, hbar

    r = np.asarray(r_angstrom, float)
    if (
        r.ndim != 1
        or not np.all(np.isfinite(r))
        or not all(
            np.isfinite(x) and x > 0 for x in (reduced_mass_u, r_e, omega_e, omega_ex_e)
        )
    ):
        raise ValueError("require finite grid and positive Morse parameters")
    depth = omega_e / (2 * omega_ex_e)
    if _cutoff(vmax) >= depth - 0.5:
        raise ValueError("requested Morse state is not bound")
    beta = (
        1e-10
        * np.sqrt(2 * reduced_mass_u * atomic_mass * omega_ex_e * electron_volt)
        / hbar
    )
    v = np.arange(vmax + 1)
    n = v[:, None]
    p = 2 * depth - 2 * n - 1
    log_y = np.log(2 * depth) - beta * (r - r_e)
    if method == "laguerre":
        y = np.exp(log_y)
        log_norm = 0.5 * (np.log(beta * p) + gammaln(n + 1) - gammaln(2 * depth - n))
        psi = np.exp(log_norm + 0.5 * (p * log_y - y)) * eval_genlaguerre(n, p, y)
    elif method == "recurrence":
        psi = _morse_recurrence(log_y, beta, 2 * depth, v)
    else:
        raise ValueError("method must be 'laguerre' or 'recurrence'")
    if not np.all(np.isfinite(psi)):
        raise FloatingPointError("nonfinite Morse wave function")
    return v * (omega_e - omega_ex_e * (v + 1)), psi
