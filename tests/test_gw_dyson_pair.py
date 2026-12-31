"""The pair Dyson projection against singles, full CI and finite-frequency identities."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg as la

from atomx.methods import pair_dyson as pair
from atomx.methods import rpa
from docs.nist_causal.gw import parent


@pytest.fixture(scope="module")
def sample():
    r = parent(2, 60)
    v = pair.build(r, lmax=2, radial=7)
    try:
        yield r, v
    finally:
        v.reference.cache.release_shared_banks()


def test_singles_are_tdhf_a_with_the_same_angular_phase_as_the_dipole(sample):
    r, v = sample
    f = v.reference
    n = len(v.spinors[-1])
    orb = dict(zip(f.keys, f.spinors, strict=True))
    pairs = tuple(rpa.ph_pairs_for(f.occupied, f.virtuals, 2, -1))
    ws = f.cache.bsp_data
    a, _ = rpa._ph_kernels(pairs, orb, f.cache, 2)
    a += np.diag([f.energies[f.keys.index(x)] - f.energies[0] for x, _ in pairs])
    d = rpa._dipole_vector(pairs, orb, ws)
    transform = np.zeros((len(pairs), n * 2))
    for i, (x, _) in enumerate(pairs):
        indices = slice(0, n) if x[1] == 1 else slice(n, None)
        u = pair._values(v.spinors[x[1]], ws).reshape(n, -1)
        t = pair._values([orb[x]], ws).reshape(-1)
        # Ordered 1s,p vs particle and time-reversed 1s hole.
        phase = (-1) ** abs(x[1])
        transform[i, indices] = phase * u @ (np.tile(ws["grw"].ravel(), 2) * t)
    assert_allclose(transform.T @ transform, np.eye(n * 2), atol=1e-9, rtol=0)
    h = v.h[np.ix_(v.primary, v.primary)] + np.eye(2 * n) * (v.energy - r.total_energy)
    assert_allclose(transform.T @ a @ transform, h, atol=1e-8, rtol=0)
    basis = np.zeros_like(v.ground)
    basis[0] = 1
    dip = pair._dipole(
        f, v.spinors, pair._channels(list(v.spinors), 0), v.channels, basis
    )
    assert not dip[~v.primary].any()
    assert_allclose(dip[v.primary], transform.T @ d, atol=1e-9, rtol=0)


def test_causal_source_and_q_background(sample):
    _, v = sample
    z = 0.826 + 0.017j
    m, vertex, bg = v.fold(z)
    full = la.solve(z * np.eye(len(v.h)) - v.h, v.source)
    assert bg.imag < 0 and np.min(la.eigvalsh(m.imag)) >= z.imag - 1e-12
    assert_allclose(la.solve(m, vertex), full[v.primary], atol=1e-12, rtol=0)
    # Analytic transpose at the same z, not conjugate transpose.
    assert_allclose(vertex @ full[v.primary] + bg, v.source @ full, atol=1e-12, rtol=0)
    with pytest.raises(ValueError):
        v.fold(-0.1j)


def test_full_signed_spectrum_and_projected_metric(sample):
    _, v = sample
    row = v.solve(audit=4)
    assert row["audit"].max() < 1e-10
    w, u = la.eigh(v.h)
    p = v.primary
    f = 2 / 3 * w * (v.source @ u) ** 2
    q = 2 / 3 * w * (v.source[~p] @ u[~p]) ** 2
    assert_allclose(row["omega"], w[:4], atol=1e-12, rtol=0)
    assert_allclose(row["strength"], f[:4], atol=1e-11, rtol=0)
    assert_allclose(
        row["primary_weight"], np.sum(u[p, :4] ** 2, axis=0), atol=1e-10, rtol=0
    )
    assert_allclose(
        row["primary_strength"] + row["interference"] + q[:4], f[:4], atol=1e-11, rtol=0
    )
    assert_allclose(
        [row["fsum"], row["alpha"]], [f.sum(), (f / w**2).sum()], atol=1e-10, rtol=0
    )
    assert 0 < v.removal_weight < 1 and w[3] < v.ionization


def test_budget_before_projection(sample):
    with pytest.raises(MemoryError):
        pair.build(sample[0], lmax=50, radial=90)
