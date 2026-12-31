"""Independent two-frequency gates, including a source invisible to charge tests."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from atomx.angular.coefficients import ckm, reduced_C_jj
from atomx.methods import gw_vertex as vertex
from atomx.methods import gw_vertex_columns as reduced
from atomx.methods import spinor_gw, spinor_sigma
from docs.gw_dyson import vertex as run


@pytest.fixture(scope="module")
def helium():
    return run.reference(8.0)[1]


def _external(ref):
    return (0, *(i for i, (_, k) in enumerate(ref.keys) if k in (1, -2)))


@pytest.mark.parametrize("z,u", [(-0.45, 0.0), (-0.45, 0.17j), (-0.85, 0.75)])
def test_ward_whole_block(helium, z, u):
    ext = tuple(i for i, (_, k) in enumerate(helium.keys) if k == -1)
    eye = np.eye(len(vertex.labels(helium)))
    a = vertex.axial(helium, ext, 1, z, u, eye)
    b = spinor_sigma.matrix(helium, ext, z)
    expected = (
        (b.sigma - spinor_sigma.matrix(helium, ext, z + u).sigma) / u
        if u
        else -b.derivative
    )
    np.testing.assert_allclose(a.sigma, b.sigma, atol=1.0e-12, rtol=0)
    np.testing.assert_allclose(a.line, expected, atol=1.0e-12, rtol=0)
    assert abs(expected[1, 0]) > 1.0e-6
    assert np.count_nonzero(a.screening) == 0


@pytest.mark.parametrize("u", [0.75, 0.17j])
def test_e1_independent_sideband_derivative(helium, u):
    z = -0.85 if u == 0.75 else -0.45
    ext = _external(helium)
    d = vertex.dipole(helium)
    obs = vertex.axial(helium, ext, 1, z, u, d, nodes=32)
    h = 1.0e-5
    plus, minus = (run.finite(helium, ext, 1, z, u, d, b, nodes=32) for b in (h, -h))
    np.testing.assert_allclose(
        (plus - minus) / (2 * h), [obs.line, obs.screening], rtol=0, atol=1.0e-9
    )
    assert abs(obs.screening[1, 0]) > 1.0e-4
    assert abs(obs.correction[0, 0]) < 1.0e-12
    if u == 0.75:
        # The sign in the first p channel flips if delta W is dropped.
        assert obs.line[1, 0].real * obs.correction[1, 0].real < 0


def test_imaginary_transfer_cancels_a_node(helium):
    u = -next(vertex._contour(12))[0]
    d = vertex.dipole(helium)
    with np.errstate(all="raise"):
        a = vertex.axial(helium, (0, 4), 1, -0.45, u, d, nodes=12)
    assert np.isfinite(a.correction).all()


def test_orientations_and_reduction():
    r, _ = run.reference(15.0)
    ref = spinor_gw.reference(r, lmax=2, roots=2)
    d = vertex.dipole(ref)
    ext = _external(ref)
    pairs, line, screen = reduced.columns(ref, -0.85, 0.75, nodes=32, tile=1)
    assert [(ref.keys[i], ref.keys[0]) for i in ext[1:]] == list(pairs)
    for m in (1, -1):
        a = vertex.axial(ref, ext, m, -0.85, 0.75, d, nodes=32)
        b = vertex.axial(ref, ext, m, -0.10, -0.75, d, nodes=32)
        scale = [reduced_C_jj(k, -1, 1) / ckm(k, m, -1, m, 1, 0) for (_, k), _ in pairs]
        for term, rev, v in (
            (a.line, b.line, line),
            (a.screening, b.screening, screen),
        ):
            np.testing.assert_allclose(term.T, rev, atol=1.0e-10, rtol=0)
            np.testing.assert_allclose(term[1:, 0] * scale, v, atol=1.0e-12, rtol=0)


def test_orbital_phase_tile_and_equal_occupation_resonance(helium):
    d = vertex.dipole(helium)
    p, line, screen = reduced.columns(helium, -0.85, 0.75, nodes=32, tile=1)
    spinors = helium.spinors.copy()
    spinors[helium.keys.index(p[0][0])] *= -1
    shifted = replace(helium, spinors=spinors)
    order, a, b = reduced.columns(shifted, -0.85, 0.75, nodes=32)
    assert order == p
    a[0] *= -1
    b[0] *= -1
    np.testing.assert_allclose((a, b), (line, screen), atol=1.0e-12, rtol=0)
    # A like-occupation resonance is a removable singularity. The magnetic
    # path evaluates the limit. The divided angular path explicitly refuses.
    u = helium.energies[helium.keys.index(p[0][0])] - helium.energies[1]
    exact = vertex.axial(helium, (0, 4), 1, -0.45, u, d, nodes=24)
    nearby = vertex.axial(helium, (0, 4), 1, -0.45, u + 1e-9, d, nodes=24)
    np.testing.assert_allclose(exact.screening, nearby.screening, atol=1.0e-10, rtol=0)
    with pytest.raises(ArithmeticError, match="coincident"):
        reduced.columns(helium, -0.45, u, nodes=24)


def test_domain_and_budget_guards(helium):
    d = vertex.dipole(helium)
    with pytest.raises(ValueError, match="gap"):
        vertex.axial(helium, (0,), 1, -0.45, 1.0, d)
    with pytest.raises(MemoryError, match="budget"):
        vertex.axial(helium, (0,), 1, -0.45, 0.0, d, max_pairs=2)
    with pytest.raises(ValueError, match="magnetic"):
        vertex.axial(helium, (0,), 3, -0.45, 0.0, d)
    with pytest.raises(ValueError, match="axial"):
        d[0, 1] = 1
        vertex.axial(helium, (0,), 1, -0.45, 0.0, d)
    with pytest.raises(ValueError, match="real"):
        reduced.columns(helium, -0.45, 0.17j)
    with pytest.raises(ValueError, match="gap"):
        reduced.columns(helium, helium.energies[0], 0.17)
    with pytest.raises(ValueError, match="tile"):
        reduced.columns(helium, -0.45, 0.17, tile=0)


def test_archived_signed_projections():
    base = Path(run.__file__).parent
    archive = json.loads((base / "vertex.json").read_text())
    assert archive["sources"] == run.sources()
    group = archive["production"]
    (row,) = [
        r
        for r in json.loads((base / "atomic.json").read_text())["cases"]
        if r["mesh"] == group["mesh"]
    ]
    assert row["spinors"] == group["spinors"]
    block = row["coherent"]
    x, y = np.array(block["x"]), np.array(block["y"])
    assert sha256(x.tobytes() + y.tobytes()).hexdigest() == group["amplitudes"]
    assert [state["index"] for state in group["bright"]] == [1, 3]
    for state in group["bright"]:
        i = state["index"]
        assert state["z"] == row["charged"]["energy"]
        assert state["u"] == block["omega"][i]
        d = sum(state["bare"])
        assert (2 / 3) * state["u"] * d**2 == pytest.approx(
            block["strength"][i], abs=1.0e-12
        )
        projection = np.zeros(2)
        for name, vector in (("forward", x[:, i]), ("backward", y[:, i])):
            lo, hi = state[name]
            assert (lo["nodes"], hi["nodes"]) == (96, 128)
            assert max(hi["max_change"]) < 1.0e-8
            v = np.array(hi["columns"])
            assert v.shape == (2, len(group["pairs"]))
            np.testing.assert_allclose(
                v @ vector, hi["projection"], atol=1.0e-13, rtol=0
            )
            projection += v @ vector
        np.testing.assert_allclose(projection / d, state["ratio"], atol=1.0e-12, rtol=0)


def test_internal_rank_is_the_only_change():
    from docs.gw_dyson import vertex_rank

    base = vertex_rank.HERE
    old = json.loads((base / "vertex.json").read_text())["production"]
    larger = json.loads((base / "vertex_rank.json").read_text())
    assert larger["sources"] == vertex_rank.sources()
    assert (old["mesh"], larger["lmax"]) == ([2, 100, 5], 6)
    assert (old["radial"], larger["radial"]) == (1062, 1255)
    for key in ("spinors", "amplitudes"):
        assert larger[key] == old[key]
    (row,) = [
        r
        for r in json.loads((base / "atomic.json").read_text())["cases"]
        if r["mesh"] == old["mesh"]
    ]
    for original, increment in zip(old["bright"], larger["bright"], strict=True):
        i = original["index"]
        assert i == increment["index"]
        projection = np.zeros(2)
        for name, leg in (("forward", "x"), ("backward", "y")):
            correction = np.array(increment[name]["delta"])
            assert correction.shape == (2, len(old["pairs"]))
            projection += correction @ np.array(row["coherent"][leg])[:, i]
        delta = projection / sum(original["bare"])
        np.testing.assert_allclose(
            delta, increment["delta_ratio"], atol=1.0e-13, rtol=0
        )
        np.testing.assert_allclose(
            delta + original["ratio"], increment["ratio"], atol=1.0e-13, rtol=0
        )
        assert increment["ratio"][0] < 0 < sum(increment["ratio"])
