"""Reference tests for the complete periodic quasiparticle cycle."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg as la

from atomx.methods import periodic_gw as gw
from atomx.methods.finite_q import BlochBlock
from docs.gw_p0 import cycle


def test_complex_nonreciprocal_contour_and_slope_against_poles():
    # Explicit two-sided W with independent, complex, noncommuting residues.
    rng = np.random.default_rng(89)

    def sample(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    t = sample((2, 3, 3, 4))
    a = np.array([[0.4, -0.2, -0.8], [0.3, -0.7, -0.4]])
    poles = np.array([-2.1, -0.8, 0.6, 1.5])
    r = sample((4, 4))
    c = np.einsum("lg,lh->lgh", r.conj(), r)
    x, w = np.polynomial.legendre.leggauss(64)
    freq = 1j * (1 + x) / (1 - x)
    weights = 2 * w / (np.pi * (1 - x) ** 2)
    wc = np.einsum("fl,lgh->fgh", np.sign(poles) / (freq[:, None] - poles), c)
    static = -np.sum(c / abs(poles[:, None, None]), axis=0)
    g = 1 / (a + freq[:, None, None])
    for power in (1, 2):
        ref = np.zeros_like(t[..., 0])
        for k, m in np.ndindex(a.shape):
            for root, residue in zip(poles, c, strict=True):
                if root * a[k, m] > 0:
                    amplitude = t[k, m].conj() @ residue.T @ t[k, m].T
                    ref[k] += (
                        (-1) ** (power - 1) * amplitude / (a[k, m] + root) ** power
                    )
        for batch in (False, True):
            value = gw._integrate(
                t, wc - static, (-g) ** power * weights[:, None, None], batch=batch
            )
            if power == 1:
                value -= gw._integrate(
                    t, static[None], np.sign(a[None]) / 2, batch=batch
                )
            assert_allclose(value, ref, rtol=0, atol=2e-11)


def inputs(n=3):
    rng = np.random.default_rng(732)
    k = np.arange(n)[:, None] * np.array([1 / n, 0, 0])
    b = np.eye(3) * 0.6
    blocks = []
    for i, x in enumerate(k):
        # Finite complex PW basis, degenerate valence doublet.
        miller = np.stack(np.meshgrid(*([np.arange(-1, 2)] * 3)), axis=-1).reshape(
            -1, 3
        )
        raw = rng.standard_normal((27, 4)) + 1j * rng.standard_normal((27, 4))
        c = la.qr(raw, mode="economic")[0].T
        blocks.append(
            BlochBlock(
                x, np.array([-1.0, -1.0, 0.7, 1.3]) + 0.02 * i, miller, c[:, None]
            )
        )

    def matrices(shape):
        a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return (a + a.swapaxes(1, 2).conj()) * 0.015

    return blocks, (n, 1, 1), b, matrices((n, 4, 4)), matrices((n, 4, 4, 3))


def test_translation_adjoint_and_closed_response():
    args = inputs()
    m = gw.project(*args, nocc=2, gmax=0.74)
    plain = gw.project(*args, nocc=2, gmax=0.74, fast=False)
    for q, r in zip(m.transfers, plain.transfers, strict=True):
        assert_allclose(q.vertex, r.vertex, atol=1e-14, rtol=0)
    y = gw.solve(m, tol=1e-10, nodes=24)
    h = gw.update(plain, y.h, nodes=48, batch=False)
    assert_allclose(h.h, y.h, atol=2e-10, rtol=0)
    assert np.max(abs(h.hartree)) > 1e-10
    assert np.max(abs(h.z[:, 0, 1])) > 1e-10
    assert 0 < np.linalg.eigvalsh(h.z).min() <= np.linalg.eigvalsh(h.z).max() <= 1
    a = gw.optical(m, y.h)
    assert a.residual < 1e-12 and a.omega.min() > 0
    assert_allclose(a.moment, 2 * np.vdot(a.source, a.h @ a.source), atol=1e-12, rtol=0)
    # Rotate the complete occupied degeneracy and rephase virtual states.
    blocks, mesh, b, v, d = args
    r = la.block_diag(np.array([[1, 1j], [1j, 1]]) / np.sqrt(2.0), 1j, -1.0)
    new = [
        replace(z, coefficients=(r.T @ z.coefficients[:, 0])[:, None]) for z in blocks
    ]
    dip = np.einsum("ai,kabx,bj->kijx", r.conj(), d, r)
    model = gw.project(new, mesh, b, r.conj().T @ v @ r, dip, nocc=2, gmax=0.74)
    cycle2 = gw.solve(model, tol=1e-10, nodes=24)
    assert_allclose(cycle2.h, r.conj().T @ y.h @ r, atol=1e-10, rtol=0)
    bse = gw.optical(model, cycle2.h)
    assert_allclose(bse.omega, a.omega, atol=1e-10, rtol=0)
    assert_allclose(bse.strength, a.strength, atol=1e-10, rtol=0)


def test_half_reciprocal_vector_uses_wrapped_adjoint():
    # At q=b1/2, reversing the momentum also shifts the field by -b1.
    args = inputs(2)
    q, ref = [
        gw.project(*args, nocc=2, gmax=0.74, fast=fast).transfers[1]
        for fast in (True, False)
    ]
    np.testing.assert_array_equal(q.partner, [1, 0])
    assert_allclose(q.vertex, ref.vertex, atol=1e-14, rtol=0)
    for i, field in enumerate(q.fields):
        (j,) = np.flatnonzero(np.all(q.fields == -field - [1, 0, 0], axis=1))
        assert_allclose(
            q.vertex[1, :, :, i], q.vertex[0, :, :, j].conj().T, atol=1e-14, rtol=0
        )


def test_reject_invalid_domains_and_budgets():
    args = inputs()
    with pytest.raises(MemoryError):
        gw.project(*args, nocc=2, gmax=0.74, max_bytes=1)
    with pytest.raises(ValueError):
        gw.project(*args, nocc=2, gmax=0.01)
    bad = list(args)
    bad[-2] = args[-2] + 1j * np.eye(4)
    with pytest.raises(ValueError, match="Hermitian"):
        gw.project(*bad, nocc=2, gmax=0.74)
    m = gw.project(*args, nocc=2, gmax=0.74)
    with pytest.raises(ArithmeticError, match="unconverged"):
        gw.solve(m, maxiter=1)
    with pytest.raises(ValueError, match="gap"):
        gw.update(m, m.vxc * 0.0)
    with pytest.raises(MemoryError):
        gw.optical(m, m.energies[:, :, None] * np.eye(4), max_bytes=1)


def test_silicon_projected_live_replay():
    d = json.loads((cycle.HERE / "cycle.json").read_bytes())
    assert d["sources"] == cycle.sources()
    path = cycle.HERE / "cycle.npz"
    assert cycle.optics.digest(path) == d["projection_sha256"]
    m = cycle.load_projection(path)
    root, row = cycle.solve(m, 32, True)
    base = d["cases"]["n2"]
    assert root.residuals[-1] < 1e-10
    for key in ("gap_eV", "min_direct_eV", "z_range", "hartree_change"):
        assert_allclose(row[key], base[key], rtol=0, atol=1e-7)
    for tag, block in row["spectra"].items():
        for key in ("real", "imag", "moment"):
            assert_allclose(block[key], base["spectra"][tag][key], rtol=0, atol=1e-6)
    assert row["spectra"]["bse"]["moment"] < row["spectra"]["qp"]["moment"]
    fine = d["cases"]["nodes"]
    assert abs(fine["gap_eV"] - row["gap_eV"]) < 1e-6
    assert all(c["residuals"][-1] < 1e-10 for c in d["cases"].values())


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Projected Si mesh and band convergence remain open",
)
def test_optical_grid_stability():
    d = json.loads((cycle.HERE / "cycle.json").read_bytes())["cases"]
    for part in ("real", "imag"):
        for metric in ("R", "MAE"):
            a, b = [d[n]["spectra"]["bse"]["score"][part][metric] for n in ("n4", "n6")]
            assert abs(a / b - 1) < 0.05
