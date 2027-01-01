"""Strong-field (driven) RIXS — Floquet extension of the KH amplitude.

First increment (SF1): a strong monochromatic pump dresses the FINAL-state
manifold while the weak probe undergoes ordinary Kramers-Heisenberg
scattering into it.  In the Floquet extended space |alpha, n> (electronic
state alpha, Fourier index n; quasi-energy E_alpha + n*w_p) the pump is
time-independent within the chosen Fourier truncation:

    H_F = H0 (x) 1  +  1 (x) n*w_p  +  V-sum over |i,n><j,n+/-1|

Dressed final states |phi_nu> = sum_{f,n} U[(f,n),nu] |f,n> give sticks at

    w_out,nu = w_in - (E_nu - E_g),      I_nu ~ |sum_f U[(f,0),nu]* d_fc|²

(the dipole is lab-frame static, so it conserves the Fourier index: from
|c,0> only |f,0> is reached — first-increment scope: dressing on the
final leg only; dressed_rixs_both includes the intermediate).

Amplitude APIs retain the full truncated space for closure checks. Only
w_out > 0 contributes to a physical spectrum. dressed_rixs_sticks applies
this mask without changing the order of the final states.

Conventions: photon-index ladder — coupling V between |i,n> and |j,n-1>
means "system absorbs one pump photon going i -> j" and enters
H_F[(i,n),(j,n-1)] = V  (quasi-energy degeneracy at E_j - E_i = w_p).
"""

from __future__ import annotations

import numpy as np


def floquet_hamiltonian(energies, omega_p, couplings, n_range):
    """Build a truncated Floquet Hamiltonian for one electronic manifold.

    energies:  list of (label, E[eV]) bare states.
    omega_p:   pump photon energy [eV].
    couplings: list of (i_label, j_label, V[eV]) with the convention
               "absorbing one pump photon drives i -> j"; the term appears
               as H_F[(i,n),(j,n-1)] = V for every n in range.
    n_range:   (n_min, n_max) Fourier truncation, INCLUSIVE.

    Returns (basis, H_F): basis = [(label, n), ...], H_F[len x len].
    """
    energies = list(energies)
    n_min, n_max = n_range
    if not energies or len(dict(energies)) != len(energies):
        raise ValueError("require nonempty manifold with distinct labels")
    if any(not np.isreal(e) or not np.isfinite(e) for _, e in energies):
        raise ValueError("bare energies must be real and finite")
    if not np.isfinite(omega_p) or omega_p <= 0 or n_min > n_max:
        raise ValueError("require positive photon energy and ordered n_range")
    ns = list(range(n_min, n_max + 1))
    basis = [(lab, n) for n in ns for lab, _ in energies]
    idx = {b: k for k, b in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim), dtype=complex)
    e_of = dict(energies)
    for k, (lab, n) in enumerate(basis):
        H[k, k] = e_of[lab] + n * omega_p
    for li, lj, V in couplings:
        if li not in e_of or lj not in e_of or not np.isfinite(V):
            raise ValueError("invalid pump coupling")

        for n in ns:
            # |i,n> <-> |j,n-1>: i absorbs a photon to become j
            a = idx.get((li, n))
            b = idx.get((lj, n - 1))
            if a is not None and b is not None:
                H[a, b] += V
                H[b, a] += np.conj(V)
    return basis, H


def dressed_rixs_sticks(
    E_g, E_c, omega_in, Gamma, energies_f, couplings_f, omega_p, n_range, d_cg, d_fc
):
    """RIXS stick spectrum into a pump-dressed final manifold.

    E_g/E_c: ground / core-hole (single intermediate) energies.
    energies_f, couplings_f, omega_p, n_range: see floquet_hamiltonian.
    d_cg:    probe dipole  <c|D|g>.
    d_fc:    dict label -> <f|D|c> emission dipoles.
    Probe dipole conserves the Fourier index (lab-static dipole): only the
    |c,0> intermediate is populated and only |f,0> components radiate.

    Returns (w_out, weight, U, basis). All paths to the same dressed
    state are summed coherently before squaring. Gamma is HWHM [eV].
    """
    w, amp, U, basis = dressed_rixs_coherent(
        E_g, E_c, omega_in, Gamma, energies_f, couplings_f, omega_p, n_range, d_cg, d_fc
    )
    return w, np.where(w > 0, abs(amp) ** 2, 0.0), U, basis


def dressed_rixs_coherent(
    E_g, E_c, omega_in, Gamma, energies_f, couplings_f, omega_p, n_range, d_cg, d_fc
):
    """As dressed_rixs_sticks, returning complex KH amplitudes."""
    _check_probe(n_range, Gamma)
    basis, H = floquet_hamiltonian(energies_f, omega_p, couplings_f, n_range)
    if d_fc.keys() - {label for label, n in basis}:
        raise ValueError("unknown final state in d_fc")
    evals, U = np.linalg.eigh(H)
    a_in = d_cg / (omega_in - (E_c - E_g) + 1j * Gamma)
    probe = np.array([d_fc.get(label, 0) if n == 0 else 0 for label, n in basis])
    return omega_in - (evals - E_g), (U.conj().T @ probe) * a_in, U, basis


def _check_probe(n_range, Gamma):
    if not n_range[0] <= 0 <= n_range[1]:
        raise ValueError("n_range must include the incident Fourier index zero")
    if not np.isfinite(Gamma) or Gamma <= 0:
        raise ValueError("Gamma must be a positive half width")


def _floquet_paths(
    energies_c, couplings_c, energies_f, couplings_f, omega_p, n_range, d_cg, d_fc
):
    """Common-Fourier-index dipole contraction in the two dressed bases."""
    bc, Hc = floquet_hamiltonian(energies_c, omega_p, couplings_c, n_range)
    bf, Hf = floquet_hamiltonian(energies_f, omega_p, couplings_f, n_range)
    eps, Uc = np.linalg.eigh(Hc)
    eta, Uf = np.linalg.eigh(Hf)
    lc = [label for label, n in bc if n == 0]
    lf = [label for label, n in bf if n == 0]
    if isinstance(d_cg, dict) and d_cg.keys() - set(lc):
        raise ValueError("unknown core state in d_cg")
    if d_fc.keys() <= set(lf):
        emission = np.array([[d_fc.get(f, 0) for c in lc] for f in lf])
    else:
        if any(
            not isinstance(k, tuple) or len(k) != 2 or k[0] not in lf or k[1] not in lc
            for k in d_fc
        ):
            raise ValueError("use either final or (final,core) keys in d_fc")
        emission = np.array([[d_fc.get((f, c), 0) for c in lc] for f in lf])
    probe = [d_cg.get(c, 0) if isinstance(d_cg, dict) else d_cg for c in lc]
    # Photon number is the outer index. No full Kronecker dipole needed.
    blocks = Uc.reshape(-1, len(lc), len(eps))
    overlap = blocks[-n_range[0]].conj().T @ probe
    dressed = Uf.conj().T @ (emission @ blocks).reshape(len(eta), len(eps))
    return eps, eta, dressed * overlap


def dressed_rixs_both(
    E_g,
    omega_in,
    Gamma,
    energies_c,
    couplings_c,
    energies_f,
    couplings_f,
    omega_p,
    n_range,
    d_cg,
    d_fc,
):
    """Coherent KH scattering with a driven intermediate and final manifold.

    Each dipole preserves Fourier index. d_cg maps c to <c|D|g>, or
    is a common scalar. d_fc maps (f,c) to <f|D|c>, or f to a value
    shared by all c. Unspecified entries are dark. Gamma is HWHM [eV].
    Returns photon energies, amplitudes, intermediate and final poles.
    """
    _check_probe(n_range, Gamma)
    eps, eta, paths = _floquet_paths(
        energies_c, couplings_c, energies_f, couplings_f, omega_p, n_range, d_cg, d_fc
    )
    amp = paths @ (1 / (omega_in - (eps - E_g) + 1j * Gamma))
    return omega_in - (eta - E_g), amp, eps, eta


def dressed_vibronic_rixs(
    E_g,
    omega_in,
    Gamma,
    energies_c,
    couplings_c,
    energies_f,
    couplings_f,
    omega_p,
    n_range,
    d_cg,
    d_fc,
    *,
    lam_c,
    lam_f,
    omega_vib,
    nmax_c,
    vmax_f,
):
    """Joint Floquet and displaced-oscillator KH scattering at T=0.

    Electronic arguments as in dressed_rixs_both. The pump acts on
    electronic manifolds only. Condon dipoles and a common oscillator
    frequency omega_vib [eV] with state-independent displacements within
    each manifold allow separation without a larger eigenproblem.
    Cutoffs are inclusive. Return (w_out, amp), both shaped
    (n_incident, n_final_Floquet, vmax_f+1). Distinct final states sum
    incoherently. Check both Fourier and vibrational cutoffs.
    """
    from atomx.embedding.vibronic import parallel_overlaps

    if not np.isfinite(omega_vib) or omega_vib <= 0:
        raise ValueError("require positive omega_vib")
    a, b = parallel_overlaps(lam_c, lam_f, nmax_c, vmax_f)
    return dressed_rixs_with_overlaps(
        E_g,
        omega_in,
        Gamma,
        energies_c,
        couplings_c,
        energies_f,
        couplings_f,
        omega_p,
        n_range,
        d_cg,
        d_fc,
        vib_c=omega_vib * np.arange(len(a)),
        vib_f=omega_vib * np.arange(len(b)),
        absorption=a,
        emission=b,
    )


def dressed_rixs_with_overlaps(
    E_g,
    omega_in,
    Gamma,
    energies_c,
    couplings_c,
    energies_f,
    couplings_f,
    omega_p,
    n_range,
    d_cg,
    d_fc,
    *,
    vib_c,
    vib_f,
    absorption,
    emission,
):
    """T=0 Condon scattering with a general separable vibrational basis.

    As in dressed_vibronic_rixs, each manifold has a common vibrational
    basis, but the surfaces may be anharmonic. vib_c and vib_f are their
    excitation energies [eV]. absorption[c] = <c|0_g>, emission[f,c] = <f|c>
    use vibrational indices and a common phase convention. The output
    retains the incident, final electronic Floquet and final vibrational axes.
    """
    from atomx.embedding.vibronic import vibronic_kernel

    if any(
        not np.isrealobj(x) or not np.all(np.isfinite(x))
        for x in (vib_f, vib_c, omega_in)
    ):
        raise ValueError("incident and vibrational energies must be finite and real")
    wi = np.atleast_1d(np.asarray(omega_in, float))
    vf = np.asarray(vib_f, float)
    if wi.ndim != 1 or vf.ndim != 1 or np.shape(emission)[:1] != vf.shape:
        raise ValueError(
            "require 1D incident energies and one energy per final overlap"
        )
    _check_probe(n_range, Gamma)
    eps, eta, paths = _floquet_paths(
        energies_c, couplings_c, energies_f, couplings_f, omega_p, n_range, d_cg, d_fc
    )
    amp = paths @ vibronic_kernel(
        wi[:, None] - (eps - E_g), Gamma, vib_c, absorption, emission
    )
    loss = eta[:, None] - E_g + vf
    return wi[:, None, None] - loss, amp
