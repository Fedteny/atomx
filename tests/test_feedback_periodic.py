"""Independent quadrature, transported finite fields, paired q and real silicon."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg as la
from scipy.special import roots_legendre

from atomx.methods import cauchy_moments as cm
from atomx.methods import optical_connection as conn
from atomx.methods import periodic_batch as batch
from atomx.methods import periodic_feedback as pf
from atomx.methods import periodic_gw as gw
from atomx.methods import periodic_induced as ind
from docs.gw_feedback import feedback
from docs.gw_p0 import cycle


def random_array(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_frequency_dependent_induced_term_direct_bubbles():
    # No time reversal: arbitrary complex, noncommuting data for both legs.
    rng = np.random.default_rng(834)
    r, a, b = [0.15 * random_array(rng, s) for s in ((8, 3), (2, 8, 3), (2, 8, 3))]
    gap = np.array([0.5, 0.7, 1, 2, -0.4, -1, -1.2, -1.6])
    probes = np.array([0, 0.3j, -0.8j, 5j])
    term = ind._sector(r, a, b, gap, probes, ind.direct)
    assert np.max(abs(term.kernel[-1] - term.kernel[0])) > 1e-3
    # Integrate Tr W(ν) δP W(ν+ω) δP, using the original field
    # representation rather than the spectral decomposition.
    x, w = roots_legendre(1120)
    f = 1j * np.tan(np.pi * x / 2)
    weights = -w / 8 / np.cos(np.pi * x / 2) ** 2

    def parts(z):
        line = np.sign(gap) / (z[:, None] - gap)
        propagator = line[:, :, None] * r
        dielectric = np.eye(3) - r.conj().T @ propagator
        return line, np.linalg.inv(dielectric)

    n, wn = parts(f)
    for v, actual in zip(probes, term.kernel, strict=True):
        p, wp = parts(f + v)

        def product(left, diag, right):
            return np.einsum(
                "xig,fi,yih->fxygh", left.conj(), diag, right, optimize=True
            )

        right = product(r[None], p, a)[:, 0] + product(b, n, r[None])[:, :, 0]
        left = product(a, p, r[None])[:, :, 0] + product(r[None], n, b)[:, 0]
        expected = np.einsum(
            "f,fbij,faji->ba",
            weights,
            wn[:, None] @ left,
            wp[:, None] @ right,
            optimize=True,
        )
        assert_allclose(actual, expected, atol=2e-12, rtol=0)


def test_fast_pole_sum_keeps_interference_and_both_signs():
    rng = np.random.default_rng(11)
    z = np.r_[0j, 0.4 + 0.002j, -0.4 - 0.002j, 0.1j, 2.7j]
    amp = random_array(rng, (4, 5007))
    for p in [np.full(5007, 0.4), np.geomspace(0.023, 57, 5007)]:
        v = cm.fold(p, amp, z)
        assert_allclose(v, ind.direct(p, amp, z), rtol=1e-12, atol=1e-9)
        assert np.max(abs(v[:, 0, 1])) > 1
    with pytest.raises(ValueError):
        cm.fold(p, amp, [0.4])
    with pytest.raises(ValueError):
        cm.fold(-p, amp, z)
    with pytest.raises(ValueError, match="poles must be real"):
        cm.fold(p + 0.1j, amp, z)


@pytest.fixture(scope="module")
def silicon():
    m = cycle.load_projection(cycle.HERE / "cycle.npz")
    b = (1 - 2 * np.eye(3)) * 2 * np.pi / (4 * m.volume) ** (1 / 3)
    links = conn.build(m, (2, 2, 2), b)
    out = batch.solve(m, links=links)
    return m, links, out


def test_analytic_gamma_derivative_against_complex_fields(silicon):
    m, links, out = silicon
    _, u = np.linalg.eigh(out.h)
    rng = np.random.default_rng(423)
    x = 0.07 * random_array(rng, (8, 4, 4))
    a, b = ind._connection_variation(m, links, u, x)
    assert np.linalg.norm(b) > 1e-4
    for phase in (1, 1j):
        t = np.zeros_like(u)
        t[:, 4:, :4] = x * phase
        t -= gw._adj(t)

        def length(scale, t=t):
            return links.dipole(m, u @ la.expm(scale * t))[:, 4:, :4]

        h = 1e-4
        diff = (length(h) - length(-h)) / (2 * h)
        assert_allclose(diff, a * phase + b * phase.conjugate(), rtol=0, atol=3e-9)


def test_periodic_live_replay(silicon):
    m, links, out = silicon
    ref = pf.solve(m, links=links, tol=1e-10)
    assert out.residuals[-1] < 1e-10
    assert_allclose(ref.h, out.h, atol=1e-9, rtol=0)
    expected = pf.update(m, out.h, links=links)
    for name in ("exchange", "correlation", "hartree", "z", "h"):
        assert_allclose(
            getattr(out.result, name), getattr(expected, name), atol=1e-11, rtol=0
        )
    ans = feedback.calculate(m, links, ref.h)
    row = feedback.measure(ans, m.volume)
    assert abs(row["moment"] - row["fixed_moment"]) > 1e-4
    assert row["residual"] < 1e-9
    ctrl = ind.response(m, ref.h, links=links, z=np.array([0.13 + 0.01j, 1e4j]))
    assert_allclose(1e8 * ctrl.alpha[-1], ctrl.moment, atol=1e-6, rtol=1e-6)
    with pytest.raises(MemoryError):
        ind.kernel(
            m,
            out.h,
            links=links,
            rotations=np.zeros((3, 8, 4, 4)),
            frequencies=[0],
            max_bytes=10,
        )
    with pytest.raises(ArithmeticError, match="unconverged"):
        batch.solve(m, links=links, maxiter=1)
    with pytest.raises(ArithmeticError, match="unconverged"):
        pf.solve(m, links=links, maxiter=1)


def test_paired_reduction_nonreciprocal_complex_orbitals():
    # 3x2x2 avoids reducing all q to self-inverse partners. Neither
    # inversion nor a real-orbital convention holds on this mesh.
    from atomx.methods.finite_q import BlochBlock

    mesh = (3, 2, 2)
    points = np.array(list(np.ndindex(mesh))) / mesh
    k = len(points)
    miller = np.array(list(np.ndindex((3, 3, 3)))) - 1
    rng = np.random.default_rng(928)
    blocks = []
    for j, x in enumerate(points):
        pw = random_array(rng, (27, 3)) * 0.03
        pw[:, 0] += np.exp(-np.sum((x + miller) ** 2, axis=1))
        c = la.qr(pw, mode="economic")[0].T
        blocks.append(
            BlochBlock(x, np.array([-0.9, 0.6, 0.95]) + j * 0.005, miller, c[:, None])
        )
    d = random_array(rng, (k, 3, 3, 3)) * 0.01
    b = np.eye(3) * 0.34
    model = gw.project(
        blocks,
        mesh,
        b,
        np.zeros((k, 3, 3)),
        d + d.swapaxes(1, 2).conj(),
        nocc=1,
        gmax=0.39,
    )
    links = conn.build(model, mesh, b)
    out = batch.solve(model, links=links)
    full = pf.update(model, out.h, links=links, batch=False)
    for name in ("exchange", "correlation", "z", "h"):
        assert_allclose(
            getattr(out.result, name), getattr(full, name), atol=2e-11, rtol=0
        )
    z = np.array([0, 0.8j, 2 + 0.04j, -2 - 0.04j])
    x = random_array(rng, (2, k, 2, 1)) * 0.08
    kw = dict(links=links, frequencies=z, rotations=x)
    plain = ind.kernel(model, out.h, **kw, paired=False)
    pair = ind.kernel(model, out.h, **kw, paired=True, fold=cm.fold)
    assert pair.poles == plain.poles
    assert_allclose(plain.kernel, pair.kernel, atol=1e-12, rtol=0)
    assert np.max(abs(plain.kernel)) > 1e-8
    terms = list(model.transfers)
    i = np.ravel_multi_index((1, 0, 0), mesh)
    terms[i] = replace(terms[i], vertex=-terms[i].vertex)
    with pytest.raises(ValueError, match="adjoint"):
        list(ind._pairs(terms, True))


def test_zero_transfer_independent_route(silicon):
    from atomx.methods import periodic_adiabatic as ad

    m, links, out = silicon
    z = np.array([0.1 + 0.007j, 0.12 + 0.01j, 0.19 + 0.023j])
    ref = ind.response(m, out.h, links=links, z=z, fold=cm.fold)
    result = ad.solve(m, out.h, links=links)
    assert_allclose(result.kernels[-1], ref.induced.kernel[-1], atol=1e-11, rtol=0)
    s = result.optical
    value = (1 / (s.omega - z[:, None]) + 1 / (s.omega + z[:, None])) @ s.strength
    assert_allclose(value, ref.static, rtol=1e-10, atol=1e-9)
    with pytest.raises(ValueError):
        ad.solve(m, out.h, links=links, orders=(8, 4))


def check_measured_sources(recorded, current):
    """Require the exact run snapshot, allowing only the new input rejection."""
    if recorded == current:
        return
    source = Path(cm.__file__).read_bytes()
    guard = b'    if np.iscomplexobj(poles):\n        raise ValueError("poles must be real")\n'
    assert source.count(guard) == 1
    original = hashlib.sha256(source.replace(guard, b"")).hexdigest()
    assert recorded == current | {"src/atomx/methods/cauchy_moments.py": original}


def test_silicon_derived_observations(silicon):
    from docs.gw_feedback import adiabatic, compare

    data = json.loads((feedback.HERE / "feedback.json").read_bytes())
    check_measured_sources(data["sources"], compare.sources())
    d = data["cases"]
    m, links, out = silicon
    ans = feedback.measure(feedback.calculate(m, links, out.h), m.volume)
    for variant, row in ans["spectra"].items():
        for part in ("real", "imag"):
            assert_allclose(
                row[part], d["n2"]["spectra"][variant][part], atol=1e-6, rtol=0
            )
    for row in d.values():
        assert row["residuals"][-1] < 1e-10
        assert row["spectra"]["dynamic"]["minimum_loss"] >= 0
        assert (
            row["spectra"]["dynamic"]["score"]["imag"]["MAE"]
            < row["spectra"]["fixed"]["score"]["imag"]["MAE"]
        )
        assert (
            row["spectra"]["dynamic"]["window_ratio"]
            > row["spectra"]["fixed"]["window_ratio"]
            > 1
        )
    zero = json.loads((feedback.HERE / "adiabatic.json").read_bytes())
    check_measured_sources(zero["sources"], adiabatic.sources())
    for part in ("real", "imag"):
        assert_allclose(
            zero["cases"]["4"]["spectra"]["static"][part],
            d["n4"]["spectra"]["static"][part],
            atol=1e-8,
            rtol=0,
        )
    for task in (
        "previous",
        "static",
        "optimized",
        "first_dynamic",
        "retry_dynamic",
        "dynamic",
    ):
        t = data[task]
        assert "".join(r["method"] for r in t["runs"]) == "ABBA"
        assert len({r["identity"] for r in t["runs"]}) == 1
        for item in t["runs"]:
            assert max(item["matrix_errors"].values()) < 1e-8
            assert max(item["max_curve_error"], item["max_moment_error"]) < 1e-6
        assert t["guard"] == all(
            max(r["load"]) <= 8 and r["cpu"] / r["wall"] >= 0.95 for r in t["runs"]
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Finite-transfer Si peak and grid are not converged",
)
def test_experimental_peak_and_stability():
    data = json.loads((feedback.HERE / "feedback.json").read_bytes())["cases"]
    a, b = [data[n]["spectra"]["dynamic"] for n in ("n3", "n4")]
    _, x, ref = feedback.samples()
    assert abs(b["peak_eV"] - x[np.argmax(ref.imag)] * cycle.q_si.EV) < 1e-5
    for part in ("real", "imag"):
        for key in ("R", "MAE"):
            assert abs(a["score"][part][key] / b["score"][part][key] - 1) < 0.05
