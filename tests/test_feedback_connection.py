"""Anchor the projected connection with analytic, complex and live Si checks."""

import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg as la

from atomx.methods import optical_connection as oc
from atomx.methods import periodic_gw as gw
from atomx.methods.finite_q import BlochBlock
from docs.gw_feedback import connection, connection_mesh, connection_qp
from docs.gw_p0 import cycle


def _adj(x):
    return x.conj().swapaxes(-2, -1)


def _analytic(n):
    # Two co-located orthogonal orbitals. W and V are the KS and QP frames.
    # Rotation about sigma_x gives i<c|d v> = -d(theta)/dk exactly.
    mesh = (n, 2, 2)
    b = 2 * np.pi * np.array([[1, 0, 0], [0.2, 1, 0], [0, -0.3, 1]])
    nk = 4 * n
    grid = np.arange(nk).reshape(mesh)
    t = 2 * np.pi * (np.arange(nk) // 4) / n

    def frame(angle):
        return np.cos(angle)[:, None, None] * np.eye(2) + 1j * np.sin(angle)[
            :, None, None
        ] * np.fliplr(np.eye(2))

    w = frame(0.3 * np.sin(t))
    qp = frame(0.3 * np.sin(t) + 0.2 * np.cos(t))
    u = _adj(w) @ qp
    tx = 2 * np.pi * np.linalg.inv(b)[:, 0]
    target = -(0.3 * np.cos(t) - 0.2 * np.sin(t))[:, None] * tx
    d = np.zeros((nk, 2, 2, 3), complex)
    d[:, 1, 0] = d[:, 0, 1] = -0.3 * np.cos(t)[:, None] * tx
    # Only the six neighbor columns are used. The vertex has the neighbor
    # on the bra and carries a Coulomb-cell factor.
    data = [None] * nk
    for j in range(3):
        for direction in (1, -1):
            p = np.roll(grid, -direction, axis=j).ravel()
            step = np.eye(3, dtype=int)[j] * direction
            idx = np.ravel_multi_index(step % mesh, mesh)
            s = np.sqrt(4 * np.pi / nk) * mesh[j] / la.norm(b[j])
            x = (_adj(w[p]) @ w * s)[..., None]
            fields = (step // mesh)[None]
            if data[idx] is not None:
                x = np.concatenate([data[idx].vertex, x], axis=-1)
                fields = np.vstack([data[idx].fields, fields])
            data[idx] = gw.Transfer(p, fields, x, None)
    model = gw.Projection(
        np.tile([-1.0, 1.0], (nk, 1)), np.zeros((nk, 2, 2)), d, 1, 1.0, tuple(data)
    )
    return model, mesh, b, u, target


def test_analytic_projector_gauge_and_cartesian_derivative():
    errors = []
    for n in (8, 16, 32):
        m, mesh, b, u, target = _analytic(n)
        links = oc.build(m, mesh, b)
        assert_allclose(
            links.dipole(m, np.broadcast_to(np.eye(2), u.shape)),
            m.dipole,
            atol=1e-14,
            rtol=0,
        )
        cv = links.dipole(m, u)[:, 1, 0]
        errors.append(float(np.max(abs(cv - target))))
        assert np.max(abs(gw._dipole(m, u)[:, 1, 0] - target)) > 0.1
    ratios = np.array(errors[:-1]) / errors[1:]
    assert np.all((ratios > 3.5) & (ratios < 4.5)), errors
    assert errors[-1] < 0.003


def test_half_reciprocal_step_and_fcc_star():
    rng = np.random.default_rng(781)
    g = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    k = np.indices((2, 2, 2)).reshape(3, -1).T / 2
    b = 0.6 * (np.ones((3, 3)) - 2 * np.eye(3))
    c = np.linalg.qr(rng.normal(size=(8, 27, 2)) + 1j * rng.normal(size=(8, 27, 2)))[
        0
    ].swapaxes(1, 2)
    blocks = [
        BlochBlock(x, np.array([-1.0, 1.0]), g, y[:, None, :])
        for x, y in zip(k, c, strict=True)
    ]
    model = gw.project(
        blocks,
        (2,) * 3,
        b,
        np.zeros((8, 2, 2)),
        np.zeros((8, 2, 2, 3)),
        nocc=1,
        gmax=0.6,
    )
    links = oc.build(model, (2,) * 3, b)
    pos = np.vstack([np.eye(3), np.ones(3)]) / 2
    shifts = np.vstack([pos, -pos])
    assert_allclose(links.weights.T @ (shifts @ b), np.eye(3), atol=1e-14)
    for edge, step in enumerate(shifts):
        for i, j in enumerate(links.partner[edge]):
            wrap = np.rint(k[i] + step - k[j]).astype(int)
            # Direct PW sum with explicit wrap and exact zero for missing modes.
            hit = np.all(g[:, None] + wrap == g[None, :], axis=2)
            ref = c[i].conj() @ hit @ c[j].T
            assert_allclose(links.overlap[edge, i], ref, atol=1e-14, rtol=0)
    assert np.max(abs(links.overlap[:4] - links.overlap[4:])) > 0.01


def test_independent_degenerate_rotations_of_ks_and_qp_frames():
    m = cycle.load_projection(cycle.HERE / "cycle.npz")
    m = replace(m, energies=np.tile([-1] * 4 + [1] * 4, (8, 1)))
    b = (2 * np.pi) / (4 * m.volume) ** (1 / 3) * (np.ones((3, 3)) - 2 * np.eye(3))
    rng = np.random.default_rng(681)

    def random():
        return rng.normal(size=(8, 4, 4)) + 1j * rng.normal(size=(8, 4, 4))

    def gauges():
        a, c = np.linalg.qr(random())[0], np.linalg.qr(random())[0]
        return np.stack([la.block_diag(x, y) for x, y in zip(a, c, strict=True)])

    def rotate(x, r):
        return np.einsum("kai,kabx,kbj->kijx", r.conj(), x, r)

    r, s = gauges(), gauges()
    qs = tuple(
        replace(
            q, vertex=np.einsum("kai,kabg,kbj->kijg", r[q.partner].conj(), q.vertex, r)
        )
        for q in m.transfers
    )
    fresh = replace(
        m, vxc=_adj(r) @ m.vxc @ r, dipole=rotate(m.dipole, r), transfers=qs
    )
    a = np.zeros_like(m.vxc, dtype=complex)
    a[:, :4, 4:] = random() * 0.04
    u = np.stack([la.expm(x - x.conj().T) for x in a])
    old = oc.build(m, (2,) * 3, b).dipole(m, u)
    after = oc.build(fresh, (2,) * 3, b).dipole(fresh, _adj(r) @ u @ s)
    assert_allclose(after, rotate(old, s), rtol=0, atol=2e-13)


def test_reject_unidentified_edges_and_frames():
    m, mesh, b, u, _ = _analytic(8)
    links = oc.build(m, mesh, b)
    with pytest.raises(ValueError, match="different projection"):
        links.dipole(replace(m), u)
    with pytest.raises(ValueError, match="unitary"):
        links.dipole(m, 2 * u)
    with pytest.raises(ValueError, match="mesh"):
        oc.build(m, mesh, b * 2)
    zero = np.broadcast_to(np.eye(2), u.shape).copy()
    zero[0] = np.fliplr(np.eye(2))
    with pytest.raises(ValueError, match="singular"):
        links.dipole(m, zero)
    edge = m.transfers[1]
    fields = replace(edge, fields=edge.fields[:1])
    with pytest.raises(ValueError, match="missing"):
        oc.build(replace(m, transfers=(None, fields, *m.transfers[2:])), mesh, b)
    x = edge.vertex.copy()
    x[0] *= -1
    with pytest.raises(ValueError, match="reverse"):
        oc.build(
            replace(m, transfers=(None, replace(edge, vertex=x), *m.transfers[2:])),
            mesh,
            b,
        )


@pytest.fixture(scope="module")
def archive():
    d = json.loads((connection.HERE / "connection.json").read_bytes())
    assert d["sources"] == connection.sources()
    return d["cases"]


def test_live_connected_silicon_and_archived_scores(archive):
    base = json.loads(connection.BASE.read_bytes())
    path = cycle.HERE / "cycle.npz"
    assert base["projection_sha256"] == cycle.optics.digest(path)
    model = cycle.load_projection(path)
    ref = archive["n2"]
    links = oc.build(model, (2,) * 3, np.array(ref["reciprocal"]))
    live = connection.solve(model, links, 32)
    for k in (
        "gap_eV",
        "correction_relative",
        "raw_difference_relative",
        "minimum_overlap",
    ):
        assert_allclose(live[k], ref[k], rtol=0, atol=1e-7)
    for name, row in live["spectra"].items():
        for obs in ("real", "imag", "moment", "window_ratio"):
            assert_allclose(row[obs], ref["spectra"][name][obs], rtol=0, atol=1e-6)
    assert set(archive) == {"n2", "n3", "n4", "n6"}
    for name, case in archive.items():
        old = base["cases"][name]
        assert case["parameters"] == old["parameters"]
        assert case["source"]["inputs_sha256"] == old["source"]["inputs_sha256"]
        assert case["residuals"][-1] < 1e-10
        assert min(case["minimum_overlap"]) > 0.6
        for row in case["spectra"].values():
            assert row["residual"] < 1e-8 and row["sum_defect"] < 1e-8
            assert abs(connection.ratio(row) - row["window_ratio"]) < 1e-12
        assert (
            case["spectra"]["full"]["lowest_eV"]
            == case["spectra"]["frozen_source"]["lowest_eV"]
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The projected Si optical response changes by more than 5% from 4 to 6 cubed",
)
def test_connected_mesh_gate(archive):
    for component in ("real", "imag"):
        for metric in ("R", "MAE"):
            a, b = [
                archive[x]["spectra"]["full"]["score"][component][metric]
                for x in ("n4", "n6")
            ]
            assert abs(a / b - 1) < 0.05


def test_all_refined_points_and_ties_have_cubic_weights():
    b = np.ones((3, 3)) - 2 * np.eye(3)
    for r in {r for ratios in connection_mesh.CASES.values() for r in ratios}:
        x, w = connection_mesh.stencil(r)
        cell = np.ravel_multi_index(
            tuple(np.rint(x * r).astype(int).T), (r,) * 3, mode="wrap"
        )
        assert_allclose(np.bincount(cell, weights=w), 1 / r**3, atol=1e-14, rtol=0)
        y = x @ b
        assert_allclose(w @ y, 0, atol=1e-13)
        tensor = (y.T * w) @ y
        assert_allclose(tensor, np.eye(3) * np.trace(tensor) / 3, atol=1e-14)
        # The point set, including ties on the Wigner-Seitz boundary, must
        # transform into itself under all signed cubic permutations.
        ref = {tuple(t): s for t, s in zip(np.rint(x * r).astype(int), w, strict=True)}
        for op, _ in connection_mesh.si_fresh.q_si.diamond_operations(b):
            assert {tuple(t @ op): s for t, s in ref.items()} == ref
    with pytest.raises(ValueError, match="refinement"):
        connection_mesh.stencil(0)


def test_microcell_energy_velocity_and_projection():
    rng = np.random.default_rng(773)
    g = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    c = la.qr(
        rng.normal(size=(27, 8)) + 1j * rng.normal(size=(27, 8)), mode="economic"
    )[0].T
    k = np.array([0.1, 0.27, 0.04])
    b = 0.6 * (np.ones((3, 3)) - 2 * np.eye(3))
    e = np.array([-1.1, -0.3, -0.2, 0.0, 0.2, 0.5, 1.0, 4.0])
    block = BlochBlock(k, e, g, c[:, None])
    r = np.linspace(0, 4, 151)
    kb = connection_mesh.si_projector.Silicon(
        connection_mesh.si_projector._radial(
            r, np.full_like(r, r[1]), np.array([r, r**2]) * np.exp(-r * r)
        ),
        np.array([1.2, -0.8, -0.8, -0.8]),
    )
    p = np.stack([(c.conj() * v) @ c.T for v in ((g + k) @ b).T])
    y = kb.overlaps(block, b, np.zeros(3))
    h0 = np.diag(e) - np.einsum("iat,jat,t->ij", y.conj(), y, kb.strength)
    a = connection_mesh.Cell(b, block, kb, p, h0)
    x = np.array([0.016, -0.021, 0.03])
    h, velocity = a.shifted(x)
    z = rng.normal(size=8) + 1j * rng.normal(size=8)
    z = z / la.norm(z)
    one = replace(block, energy_ha=np.zeros(1), coefficients=(z @ c)[None, None, :])
    gg = (g + k) @ b
    kinetic = 0.5 * (np.sum((gg + x) ** 2, axis=1) - np.sum(gg**2, axis=1))
    ref = (
        abs(z) ** 2 @ e
        + abs(z @ c) ** 2 @ kinetic
        + kb.expectation(one, b, x, nocc=1)
        - kb.expectation(one, b, np.zeros(3), nocc=1)
    )
    assert_allclose(np.vdot(z, h @ z), ref, rtol=0, atol=1e-13)
    for j, step in enumerate(np.eye(3) * 1e-5):
        fd = (a.shifted(x + step)[0] - a.shifted(x - step)[0]) / 2e-5
        assert_allclose(velocity[j], fd, atol=1e-9, rtol=0)
    energy, gaps, strength = connection_mesh.transition(a, x)
    w, u = la.eigh(h)
    fresh = replace(
        block,
        energy_ha=w,
        coefficients=(u.T @ c)[:, None],
        k_fractional=k + x @ np.linalg.inv(b),
    )
    waves = fresh.coefficients[:, 0]
    v = np.einsum("cg,vg,gx->cvx", waves[4:].conj(), waves[:4], gg + x) + kb.velocity(
        fresh, b
    )
    assert_allclose(energy, w, atol=1e-13)
    assert_allclose(
        strength, np.mean(abs(v) ** 2, axis=-1) / gaps**2, rtol=0, atol=1e-12
    )


def _scores(row):
    with np.load(cycle.optics.ARCHIVE, allow_pickle=False) as data:
        nk = data["nk"]
    ref = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    eps = np.array(row["real"]) + 1j * np.array(row["imag"])
    assert abs(connection.ratio(row) - row["window_ratio"]) < 1e-12
    expected = cycle.optics.score(eps, ref)
    for name in ("real", "imag"):
        for key in ("MAE", "R", "r"):
            assert abs(expected[name][key] - row["score"][name][key]) < 1e-10
    x = cycle.optics.coordinates(nk) * connection_mesh.EV
    assert abs(row["peak_eV"] - x[eps.imag.argmax()]) < 1e-12


def _delta(row, other):
    return max(
        abs(row["score"][name][key] / other["score"][name][key] - 1)
        for name in ("real", "imag")
        for key in ("R", "MAE")
    )


def test_fine_integration_replays_and_matches_independent_scf():
    d = json.loads((connection.HERE / "connection_mesh.json").read_bytes())
    assert d["sources"] == connection_mesh.sources()
    ref = json.loads(connection_mesh.REF.read_bytes())["optical"]
    by = {}
    for n in (7, 14):
        case = d["cases"][str(n)]
        base = next(x for x in ref if x["mesh"] == n)
        assert case["source"] == base["source"]
        for row in case["rows"]:
            _scores(row)
            by[n, row["grid"], row["cut"]] = row
            if row["grid"] == n:
                want = next(
                    x
                    for x in base["results"]
                    if x["operator"] == "kb" and x["cut_eV"] == row["cut"]
                )
                for part in ("real", "imag"):
                    assert_allclose(row[part], want[part], atol=1e-8, rtol=0)
                assert abs(row["moment"] / 8 - want["ratio_to_local"]) < 1e-10
    for cut in (40, 80, 120):
        for x, y in [
            (by[7, 14, cut], by[14, 14, cut]),
            (by[7, 42, cut], by[14, 42, cut]),
            (by[14, 28, cut], by[14, 42, cut]),
        ]:
            assert x["peak_eV"] == y["peak_eV"]
            assert _delta(x, y) < 0.05
            assert abs(x["window_ratio"] / y["window_ratio"] - 1) < 0.01


def test_qp_dispersion_derivative_and_averages_are_gauge_covariant():
    rng = np.random.default_rng(231)
    # Two sites along one edge with nontrivial complex vv and cc links.
    x = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))
    a = np.linalg.qr(x)[0]
    p = np.array([[1, 0], [1, 0]])
    weights = dict(partner=p, vectors=np.array([[0.5, 0, 0], [-0.5, 0, 0]]))
    t = np.stack((a, _adj(a[::-1])))
    assert np.max(abs(t[0] - t[1])) > 0.1
    d = np.zeros((2, 8, 8, 3), complex)
    d[:, 4:, :4, :] = rng.normal(size=(2, 4, 4, 3)) + 1j * rng.normal(size=(2, 4, 4, 3))
    d[:, :4, 4:, :] = d[:, 4:, :4, :].conj().swapaxes(1, 2)
    e = np.array(
        [
            [-1, -1, -0.5, -0.5, 0.1, 0.1, 0.8, 0.8],
            [-0.9, -0.9, -0.6, -0.6, 0.17, 0.17, 1.0, 1.0],
        ]
    )
    v, _ = connection_qp.velocity(e, d, t, weights)
    r = np.stack(
        [la.block_diag(*np.linalg.qr(y.reshape(4, 2, 8)[:, :, :2])[0]) for y in x]
    )
    dip = np.einsum("kai,kabx,kbj->kijx", r.conj(), d, r)
    v2, _ = connection_qp.velocity(e, dip, _adj(r) @ t @ r[p], weights)
    assert_allclose(v2, _adj(r)[:, None] @ v @ r[:, None], rtol=0, atol=1e-13)
    assert_allclose(
        v[:, 0, 4:, :4],
        1j * (e[:, 4:, None] - e[:, None, :4]) * d[:, 4:, :4, 0],
        atol=1e-14,
    )
    for delta in (np.zeros(3), np.array([0.02, -0.04, 0.03])):
        old = connection_qp.expand(e, d, v, delta)
        fresh = connection_qp.expand(e, dip, v2, delta)
        assert_allclose(old[0], fresh[0], rtol=0, atol=1e-13)
        for i in (2, 3):
            assert_allclose(
                np.sum(old[1] * old[i], axis=(1, 2)),
                np.sum(fresh[1] * fresh[i], axis=(1, 2)),
                rtol=0,
                atol=1e-11,
            )
    with pytest.raises(ValueError, match="rank-deficient"):
        connection_qp.velocity(e, d, 0 * t, weights)


@pytest.fixture(scope="module")
def dispersion():
    d = json.loads((connection.HERE / "connection_qp.json").read_bytes())
    assert d["sources"] == connection_qp.sources()
    return d["cases"]


@pytest.mark.parametrize("n", [4, 6])
def test_replay_qp_dispersion_on_live_anchors(archive, dispersion, n):
    expected = dispersion[str(n)]
    anchor = expected["anchor"]
    a = archive[f"n{n}"]
    path = connection.HERE / f"connection_anchors{n}.npz"
    assert cycle.optics.digest(path) == anchor["sha256"]
    assert anchor["sources"] == connection_qp.anchors.sources()
    assert anchor["parameters"] == a["parameters"]
    assert anchor["source"]["inputs_sha256"] == a["source"]["inputs_sha256"]
    assert anchor["residuals"][-1] < 1e-10
    with np.load(path, allow_pickle=False) as data:
        e, u, b, p, w, t = [
            data[k] for k in ("e", "u", "b", "partner", "weights", "overlap")
        ]
        np.testing.assert_allclose(
            _adj(u) @ u, np.broadcast_to(np.eye(8), u.shape), rtol=0, atol=1e-12
        )
        vx, minimum = connection_qp.velocity(
            e, data["qp_d"], _adj(u) @ t @ u[p], dict(partner=p, vectors=w)
        )
        assert_allclose(minimum, expected["qp"]["minimum"], atol=1e-12, rtol=0)
        rows = connection_qp.compute(
            e, data["qp_d"], vx, np.full(len(e), 2 / len(e)), b, n, (1, 3, 5)
        )
    for got, want in zip(rows, expected["qp"]["rows"], strict=True):
        _scores(want)
        assert got["grid"] == want["grid"] and got["operator"] == want["operator"]
        for field in ("real", "imag", "moment", "rms_gap_change_eV", "window_ratio"):
            assert_allclose(got[field], want[field], rtol=0, atol=1e-8)
        if got["grid"] == n:
            assert_allclose(got["imag"], a["spectra"]["qp"]["imag"], atol=1e-6, rtol=0)
    for name in ("7", "14"):
        for row in dispersion[name]["rows"]:
            _scores(row)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Eight-band first-order interpolation fails the direct KS mesh control",
)
def test_first_order_interpolation_against_independent_ks(dispersion):
    direct, refined = [
        next(
            row
            for row in dispersion[name]["rows"]
            if row["grid"] == 14 and row["operator"] == "moving"
        )
        for name in ("14", "7")
    ]
    assert _delta(refined, direct) < 0.05
    assert abs(refined["window_ratio"] / direct["window_ratio"] - 1) < 0.01
    assert refined["peak_eV"] == direct["peak_eV"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Converged independent-particle mesh still misses the measured peak",
)
def test_independent_particle_peak():
    data = json.loads((connection.HERE / "connection_mesh.json").read_bytes())
    row = next(
        r for r in data["cases"]["14"]["rows"] if r["grid"] == 42 and r["cut"] == 120
    )
    with np.load(cycle.optics.ARCHIVE, allow_pickle=False) as source:
        nk = source["nk"]
    experiment = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    assert np.argmax(row["imag"]) == np.argmax(experiment.imag)
