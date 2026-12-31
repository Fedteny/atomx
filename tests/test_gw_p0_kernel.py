"""Direct checks of both GW ring variations and the projected response."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg as la

from atomx.methods import gw_response, gw_vertex, rpa, spinor_gw
from docs.gw_dyson import observations
from docs.gw_dyson.vertex import reference
from docs.gw_p0 import kernel


@pytest.fixture(scope="module")
def helium():
    _, f = reference(8.0, roots=2)
    try:
        yield f
    finally:
        f.cache.release_shared_banks()


def _geometry(f, vector, transport):
    """Entire pair tensor including both signed magnetic transfers and pp/hh."""
    states = gw_vertex._states(f)
    rad, _, m = states
    occ = (rad == 0).astype(int)
    eps = f.energies[rad]
    n = len(vector) // 2
    d = np.zeros((len(rad), len(rad)), dtype=vector.dtype)
    ids = {x: i for i, x in enumerate(gw_vertex.labels(f))}
    pairs = rpa.ph_pairs_for(f.occupied, f.virtuals, 2, -1)
    for a, (p, h) in enumerate(pairs):
        for mm, c in rpa._ph_tensor(p[1], h[1], 2):
            i, j = ids[f.keys.index(p), mm], ids[0, mm]
            d[i, j] = vector[a] * c
            d[j, i] = -vector[a + n] * c
    if transport == "boost":
        pp = gw_vertex.dipole(f) * np.sqrt(3)
        pp[occ == 1] = 0
        pp[:, occ == 1] = 0
        orbitals = dict(zip(f.keys, f.spinors, strict=True))
        bare = rpa._dipole_vector(pairs, orbitals, f.cache.bsp_data)
        d += pp * ((vector[:n] - vector[n:]) @ bare) / (2 * (bare @ bare))
    for q in sorted(set((m[:, None] - m).ravel())):
        i, j = np.nonzero(m[:, None] - m == q)
        v = gw_vertex._bare(f, states, i, j)
        gen = (
            d[np.ix_(i, i)] * (j[:, None] == j) - (i[:, None] == i) * d.T[np.ix_(j, j)]
        )
        yield v, gen, eps[i] - eps[j], occ[j] - occ[i]


def _direct(f, amp, transfer, transport, nodes=24):
    """Contract δP and δ²P without rotating v or using mode residues."""
    terms = np.zeros(2, complex)
    for v, d, e, s in _geometry(f, amp, transport):
        times = d.T @ d + d @ d.T

        def screened(y, v=v, s=s, e=e):
            p = np.diag(s / (y - e))
            w = la.solve(np.eye(len(v)) - v @ p, v)
            return p, w

        for z, c in gw_vertex._contour(nodes):
            z -= transfer / 2
            p, w = screened(z)
            r, b = screened(z + transfer)
            # Shift the contour for the adjoint time order. No polarization
            # pole crosses it at the transfers used in this test.
            d0 = d @ p - r @ d
            d1 = p @ d.T - d.T @ r
            terms[0] += (
                c
                / 2
                * np.trace(
                    (w - v) @ (-0.5 * (times @ p + p @ times) + d.T @ r @ d)
                    + (b - v) @ d @ p @ d.T
                )
            )
            terms[1] += c / 2 * np.trace(b @ d0 @ w @ d1)
    return terms


def _finite(geometry, h):
    """Recompute ring energy via plasmon formula after finite unitary rotation."""
    corr = 0.0
    for v, d, e, s in geometry:
        u = la.expm(h * d)
        a = s != 0
        if not a.any():
            continue
        matrix = u.conj().T @ v @ u
        H = matrix[np.ix_(a, a)] + np.diag(abs(e[a]))
        modes = la.eigvals(np.diag(s[a]) @ H)
        assert abs(modes.imag).max() < 1.0e-10
        corr += 0.25 * (abs(modes).sum() - np.trace(H).real)
    return corr


def _instantaneous(model):
    a = model.tdhf
    vectors = np.block([[a.x, a.y], [a.y, a.x]])
    inverse = la.inv(vectors)
    return inverse.T @ np.diag(np.tile(a.omega, 2)) @ inverse


@pytest.mark.parametrize("transport", ["ph", "boost"])
def test_two_time_signed_kernel_and_no_double_count(helium, transport):
    model = gw_response.build(helium, transport=transport)
    n = len(model.pairs)
    H = _instantaneous(model)
    J = np.diag(np.repeat([1.0, -1.0], n))
    dx = np.random.default_rng(427).normal(size=2 * n)
    dx /= la.norm(dx)
    for u in [0, 0.75, 0.18j]:
        direct = _direct(helium, dx, u, transport)
        assert abs(direct[1]) > 1.0e-6
        explicit = [
            dx @ (b.inverse(u) - H + u * J) @ dx for b in (model.fixed, model.full)
        ]
        assert_allclose(explicit, np.cumsum(direct), atol=1.0e-10, rtol=0)
        assert_allclose(dx @ model.induced(u) @ dx, direct[1], atol=1.0e-10, rtol=0)
    # Evaluate the same response as a self-consistent vertex equation.
    z = 0.4 + 0.08j
    bare = np.tile(model.full.dipole, 2)
    initial = H - z * J
    kernel = model.full.inverse(z) - initial
    phi = bare.copy()
    for _ in range(60):
        phi = bare - kernel @ la.solve(initial, phi)
    assert_allclose(
        bare @ la.solve(initial, phi) / 3, model.full.alpha(z), atol=1.0e-10, rtol=0
    )


@pytest.mark.parametrize("transport", ["ph", "boost"])
def test_finite_field_stationarity_and_curvature(helium, transport):
    model = gw_response.build(helium, transport=transport)
    K = model.full.inverse(0) - _instantaneous(model)
    n = len(model.pairs)
    rng = np.random.default_rng(427)
    for direction in (
        rng.normal(size=n),
        1j * rng.normal(size=n),
        model.full.dipole * 1j,
    ):
        t = direction / la.norm(direction)
        y = np.r_[t, t.conj()]
        geometry = list(_geometry(helium, y, transport))
        base = _finite(geometry, 0.0)

        def slope(h, geometry=geometry, base=base):
            plus, minus = (_finite(geometry, s) for s in (h, -h))
            assert abs(plus - minus) / (2 * h) < 1.0e-9
            return (plus + minus - 2 * base) / h**2

        observed = (4 * slope(0.002) - slope(0.004)) / 3
        assert_allclose(observed, y.conj() @ K @ y, atol=1.0e-7, rtol=0)


@pytest.mark.parametrize("key", ["fixed", "full"])
def test_dense_augmented_response(helium, key):
    model = gw_response.build(helium, transport="boost")
    ring = getattr(model, key)
    n = ring.n
    poles = np.concatenate([t.poles for t in ring.blocks])
    cols = np.column_stack([t.v for t in ring.blocks])
    H = la.block_diag(ring.instantaneous, np.diag(np.tile(poles, 2)))
    J = np.r_[np.repeat([1, -1], n), np.repeat([1, -1], len(poles))]
    H[: 2 * n, 2 * n :] = np.column_stack([cols, np.roll(cols, n, axis=0)])
    H[2 * n :, : 2 * n] = H[: 2 * n, 2 * n :].T
    # Cholesky congruence is independent of the subthreshold Newton solve.
    a = la.cholesky(H, lower=True)
    w, x = la.eigh((a.T * J) @ a)
    x = la.solve_triangular(a.T, x[:, w > 0], lower=False) * np.sqrt(w[w > 0])
    w = w[w > 0]
    f = (2 / 3) * w * (np.tile(ring.dipole, 2) @ x[: 2 * n]) ** 2
    low = ring.lowest()
    assert_allclose(low.omega, w[:4], atol=1e-11, rtol=0)
    assert_allclose(low.strength, f[:4], atol=1e-10, rtol=0)
    assert_allclose(
        low.auxiliary_norm,
        (J[2 * n :, None] * x[2 * n :, :4] ** 2).sum(axis=0),
        atol=1e-11,
        rtol=0,
    )
    assert_allclose(ring.fsum, sum(f), atol=1.0e-11, rtol=0)
    z = 0.3 + 0.17j
    assert_allclose(ring.alpha(z), (f / (w * w - z * z)).sum(), atol=1.0e-11, rtol=0)
    assert ring.alpha(z).imag > 0


def test_parity_and_orbital_covariance():
    result, _ = reference(12.0, roots=2)
    f = spinor_gw.reference(result, lmax=2, roots=2)
    a = gw_response.build(f, transport="boost")
    s = np.where(np.arange(len(f.keys)) % 2, 1.0, -1.0)
    b = gw_response.build(
        replace(f, spinors=f.spinors * s[:, None, None]), transport="boost", split=False
    )
    signs = np.tile([s[f.keys.index(p)] * s[0] for p, h in a.pairs], 2)
    for old, new in [(a.full, b.full), (a.fixed, b.fixed)]:
        assert_allclose(
            old.inverse(0.51 + 0.05j),
            new.inverse(0.51 + 0.05j) * np.outer(signs, signs),
            atol=1.0e-10,
            rtol=0,
        )
        assert_allclose(old.alpha(0.53), new.alpha(0.53), atol=1.0e-10, rtol=0)
        assert sum(len(x.poles) for x in old.blocks) < sum(
            len(x.poles) for x in new.blocks
        )


def test_refusals(helium):
    with pytest.raises(MemoryError):
        gw_response.build(helium, max_bytes=5)
    with pytest.raises(ValueError):
        gw_response.build(helium, transport="unknown")
    with pytest.raises(ValueError):
        gw_response.build(replace(helium, energies=-helium.energies))
    with pytest.raises(ValueError):
        gw_response.build(helium).full.alpha(-0.2j)


@pytest.fixture(scope="module")
def archive():
    data = json.loads(Path(kernel.__file__).with_suffix(".json").read_bytes())
    assert data["sources"] == kernel.sources()
    return data


def test_joint_gates_and_replay(archive):
    for name, mesh in kernel.JOBS.items():
        cases = archive[name]["cases"]
        assert [t["mesh"] for t in cases] == [list(k) for k in mesh for _ in range(2)]
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            assert a["spinors"] == b["spinors"]
            assert (a["transport"], b["transport"]) == ("ph", "boost")
            assert abs(a["full"]["fsum"] - 2) > abs(b["full"]["fsum"] - 2)
            assert_allclose(
                a["full"]["alpha"], b["full"]["alpha"], atol=1.0e-10, rtol=0
            )
            for row in (a, b):
                assert row["fixed"]["roots"] == row["full"]["roots"] == [1, 3]
                assert abs(row["full"]["error_alpha"]) < abs(
                    row["fixed"]["error_alpha"]
                )
                for q in ("error_eV", "error_f"):
                    assert np.all(
                        abs(np.array(row["full"][q])) < abs(np.array(row["fixed"][q]))
                    )
                for m in ("fixed", "full"):
                    p = row[m]
                    assert min(p["strength"]) >= 0 and sum(p["strength"]) < p["fsum"]
                    assert_allclose(
                        np.array(p["primary"]) + p["auxiliary"], 1, atol=1.0e-10, rtol=0
                    )
                    assert max(p["residual"]) < 1.0e-7
    old = Path(kernel.__file__).resolve().parents[1] / "gw_dyson" / "pair.json"
    baseline = next(
        x
        for x in json.loads(old.read_bytes())["cases"]
        if x["mesh"] == [2, 5, 14] and x["residual_p"]
    )
    assert archive["larger"]["cases"][1]["parent"] == baseline["spinors"]
    bench = archive["bench"]
    assert bench["max_error"] < 1e-7
    assert bench["spinors"] == archive["main"]["cases"][0]["spinors"]
    assert [r["split"] for r in bench["measurements"]] == [
        False,
        True,
        True,
        False,
        True,
        False,
        False,
        True,
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Projected dynamic ring kernel misses the absolute Hanle strength",
)
def test_boost_absolute_intensity(archive):
    full = archive["larger"]["cases"][1]["full"]
    assert abs(full["error_f"][0]) <= observations.HE_F[2].uncertainty
