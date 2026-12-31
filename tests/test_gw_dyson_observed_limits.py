"""Small augmented-space oracles and bare-shell limits for matrix GW."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from atomx.methods import dyson_spinor as ds
from atomx.methods import rpa, spinor_bse, spinor_gw, spinor_sigma
from docs.nist_causal.gw import parent


def test_neutral_residues_against_augmented_rpa():
    # Two overlapping sectors with signed couplings and a non-diagonal B.
    a = np.array([[1.1, 0.22], [0.22, 2.0]])
    b = np.array([[-0.15, 0.18], [0.18, 0.16]])
    d = np.array([0.9, -0.45])
    v = np.array([[-0.4, 0.13, 0.0], [0.25, 0.35, -0.28]])
    poles = np.array([4.0, 5.0, 5.5])
    r = ds.Response(
        a,
        b,
        d,
        (
            ((0, 1), ds.Block(poles[:2], v[:, :2])),
            ((1,), ds.Block(poles[2:], v[1:, 2:])),
        ),
    )
    forward = np.block([[a, v], [v.T, np.diag(poles)]])
    backward = np.pad(b, (0, 3))
    w, u = np.linalg.eig(np.block([[forward, backward], [-backward, -forward]]))
    assert np.isrealobj(w)
    idx = np.argsort(w)[5:]
    w = w[idx]
    x, y = np.split(u[:, idx], 2)
    norm = np.sum(x**2 - y**2, axis=0)
    f = 2 / 3 * w * (d @ (x[:2] + y[:2])) ** 2 / norm
    low = r.lowest(2)
    assert_allclose(low.omega, w[:2], atol=1e-9, rtol=0)
    assert_allclose(low.strength, f[:2], atol=1e-9, rtol=0)
    q = np.sum(x[2:] ** 2 - y[2:] ** 2, axis=0) / norm
    assert_allclose(low.auxiliary_norm, q[:2], atol=1e-9, rtol=0)
    assert_allclose(r.fsum, sum(f), rtol=1e-12)
    for z in (0, 0.87 + 0.11j):
        assert_allclose(r.alpha(z), sum(f / (w**2 - z**2)), rtol=1e-12)


@pytest.fixture(scope="module")
def helium():
    # At most 153 rows in the explicit charged Hamiltonian.
    ref = spinor_gw.reference(parent(2, 60), lmax=2, roots=4)
    try:
        yield ref
    finally:
        ref.cache.release_shared_banks()


def test_matrix_dyson_moments_and_ward(helium):
    g = ds.dyson(helium, -1)
    e = helium.energies[list(g.indices)]
    eye = np.eye(len(e))
    z, t = 0.15 + 0.08j, -0.33 + 0.26j
    s = spinor_sigma.matrix(helium, g.indices, z, tile=3)
    assert abs(s.sigma[0, 1]) > 1e-10
    assert_allclose(g.inverse(z), np.diag(z - e) - s.sigma, atol=1e-13, rtol=0)
    assert_allclose(g.charge(z, z), eye - s.derivative, atol=1e-13, rtol=0)
    assert_allclose(
        (z - t) * g.charge(z, t), g.inverse(z) - g.inverse(t), atol=1e-13, rtol=0
    )
    v = np.column_stack([b.v for b in g.blocks])
    p = np.concatenate([b.poles for b in g.blocks])
    w, u = np.linalg.eigh(np.block([[np.diag(e), v], [v.T, np.diag(p)]]))
    x = u[: len(e)]
    assert_allclose(x @ x.T, eye, atol=1e-12, rtol=0)
    assert_allclose((x * w) @ x.T, np.diag(e), atol=1e-12, rtol=0)
    assert_allclose(g.green(z), (x / (z - w)) @ x.T, atol=1e-12, rtol=0)
    bracket = (1.12 * e[0], 0.88 * e[0])
    (i,) = np.flatnonzero((bracket[0] < w) & (w < bracket[1]))
    root = g.root(0, bracket)
    assert root.energy == pytest.approx(w[i], abs=1e-10)
    a = root.amplitude
    assert_allclose(np.outer(a, a), np.outer(x[:, i], x[:, i]), atol=1e-10, rtol=0)
    assert_allclose(a @ g.charge(root.energy, root.energy) @ a, 1, rtol=1e-12)
    with pytest.raises(ValueError):
        g.green(-0.1j)
    with pytest.raises(ValueError):
        g.root(0, (p.min(), p.max()))


def test_bare_gap_diagonal_recovers_both_time_orderings_and_screening(helium):
    view = ds.helium_response(helium)
    ids = {key: i for i, key in enumerate(helium.keys)}
    pairs = [(ids[p], ids[h]) for p, h in view.pairs]
    active = sorted({i for pair in pairs for i in pair})
    s = spinor_gw.screen(helium, active, save_poles=active)
    da, _ = spinor_bse._correlation(helium, pairs, s.blocks)
    assert abs(da.diagonal()).max() > 1e-10
    orbitals = dict(zip(helium.keys, helium.spinors, strict=True))
    kernel, _ = rpa._ph_kernels(view.pairs, orbitals, helium.cache, 2)
    e = helium.energies
    for i, (p, h) in enumerate(pairs):
        gap = e[p] - e[h]
        # At the bare gap the diagonal kinetic term cancels the frequency.
        sep = view.separate._fold(gap)[i, i]
        coh = view.coherent._fold(gap)[i, i]
        sigma = s.poles[p].at(e[p])[0] - s.poles[h].at(e[h])[0]
        assert_allclose(sep - kernel[i, i], sigma, atol=1e-13, rtol=0)
        assert_allclose(coh - sep, da[i, i], atol=1e-13, rtol=0)
