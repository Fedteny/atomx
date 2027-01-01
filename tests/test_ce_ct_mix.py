"""Determinant expansions in 4900 spin products for the NOCI contractions."""

import numpy as np
import pytest

from docs.branch_physics import ce_ct_mix as mix

pytest.importorskip("pyscf")
from pyscf import ao2mo, fci, lib
from test_ce_orbital import _args
from test_ce_orbital import h8 as h8


def _trial(o, v, rng):
    # Three independent particle directions with one remaining virtual.
    p = v @ np.linalg.qr(rng.normal(size=(4, 4)))[0]
    rotation = np.linalg.qr(np.eye(5) + 0.1 * rng.normal(size=(5, 5)))[0]
    occ = np.column_stack((o, p[:, 3])) @ rotation[:, :4]
    x = rng.normal(size=(4, 3))
    return occ, p[:, :3], x / np.linalg.norm(x)


def _oracle(mf, bath, states):
    c = mf.mo_coeff
    strings = fci.cistring.gen_occslst(range(8), 4)
    transform = c.T @ mf.get_ovlp()
    h = c.T @ mf.get_hcore() @ c
    eri = ao2mo.kernel(mf.with_df.get_eri(), c, compact=False).reshape((8,) * 4)
    op = fci.direct_spin1
    ham = op.absorb_h1e(h, eri, 8, 8, 0.5)
    field = c.T @ lib.unpack_tril(bath) @ c

    def det(frame):
        return np.linalg.det((transform @ frame)[strings])

    ground = np.outer(det(c[:, :4]), det(c[:, :4]))
    e0 = op.energy(h, eri, ground, 8, 8)
    dm0 = op.make_rdm1(ground, 8, 8)
    ci = []
    for o, p, x in states:
        active = np.zeros(len(strings))
        for i, j in np.ndindex(x.shape):
            f = o.copy()
            f[:, i] = p[:, j]
            active += x[i, j] * det(f)
        u = np.outer(det(o), active)
        ci.append((u + u.T) / np.sqrt(2))
    out = np.stack([op.contract_2e(ham, x, 8, 8) for x in ci])
    b = np.einsum("ipq,jpq->ij", ci, ci)
    f = np.einsum("ipq,jpq->ij", ci, out) - e0 * b
    q = np.array(
        [
            [
                np.einsum("aij,ji->a", field, op.trans_rdm1(x, y, 8, 8) - dm0 * b[i, j])
                for j, y in enumerate(ci)
            ]
            for i, x in enumerate(ci)
        ]
    )
    t = np.stack([op.trans_rdm1(ground, x, 8, 8)[4:, :4].T / np.sqrt(2) for x in ci])
    return b, f, q, t


def test_interacting_singlets(h8):
    mf, o, v, _, bath = _args(h8, True)
    rng = np.random.default_rng(28)
    states = [_trial(o, v, rng) for _ in range(3)]
    z = lib.unpack_tril(mf.with_df._cderi).transpose(1, 0, 2)
    args = (mf.get_ovlp(), mf.get_hcore(), z, bath, o, v)
    got = mix.matrices(*args, states)
    for a, b in zip(got, _oracle(mf, bath, states), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    i, j = states[:2]
    a = mix._element(*args[:3], i, j)
    b = mix._element(*args[:3], j, i)
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-13, rtol=0)
    np.testing.assert_allclose(a[2], b[2].T, atol=1e-13, rtol=0)
    with pytest.raises(ArithmeticError, match="dependent"):
        mix.matrices(*args, [i, i])
    with pytest.raises(ValueError, match="invalid real"):
        mix.matrices(*args, [(i[0], i[1], i[2] * 0.999)])
    with pytest.raises(ValueError, match="metric"):
        mix.matrices(*args, [(i[0], o[:, :3], i[2])])


def test_singular_cross_overlap(h8):
    mf, o, v, _, bath = _args(h8, True)
    z = lib.unpack_tril(mf.with_df._cderi).transpose(1, 0, 2)
    x = np.zeros((4, 3))
    x[0, 0] = 1.0
    y = x.copy()
    y[0, 0] = 0
    y[2, 1] = -1
    states = [(o, v[:, :3], x), (o, v[:, :3], y)]
    got = mix.matrices(mf.get_ovlp(), mf.get_hcore(), z, bath, o, v, states)
    for a, b in zip(got, _oracle(mf, bath, states), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    assert abs(got[0][0, 1]) < 1e-12
    assert abs(got[1][0, 1]) > 1e-6


def test_common_field_covariance():
    rng = np.random.default_rng(217)
    s = np.array([[1, 0.46], [0.46, 1]])
    h = np.array([[2, 0.1], [0.1, 1.0]])
    q = rng.normal(size=(2, 2, 14)) * 0.03
    q = q + q.transpose(1, 0, 2)
    rot = np.array([[1, -0.3], [0.6, -1]])
    avg, x = mix.common(s, h, q)
    r, y = mix.common(
        rot.T @ s @ rot, rot.T @ h @ rot, np.einsum("ia,ijq,jb->abq", rot, q, rot)
    )
    np.testing.assert_allclose(rot.T @ avg @ rot, r, atol=1e-13, rtol=0)
    np.testing.assert_allclose(x, y, atol=1e-13, rtol=0)

    def energy(u):
        return 0.5 * np.trace(np.linalg.solve(s, h - q @ u)) + 0.5 * u @ u

    assert energy(x) == pytest.approx(
        0.5 * np.trace(np.linalg.solve(s, avg)), abs=1e-13
    )
    for z in 0.001 * np.eye(len(x)):
        assert energy(x) <= energy(x + z)
        assert energy(x) <= energy(x - z)


def test_interaction_records():
    import json
    from pathlib import Path

    path = Path(mix.__file__)
    data = json.loads(path.with_suffix(".json").read_bytes())
    states = json.loads(path.with_name("ce_ct_states.json").read_bytes())
    assert data["sha256"][
        "docs/branch_physics/ce_ct_states.json"
    ] == mix.ce_structure.sha(path.with_name("ce_ct_states.json"))
    for k in (path, Path(mix.ce_ct_states.__file__)):
        src = data if k == path else states["source"]
        assert src["sha256"][
            str(k.resolve().relative_to(mix.ce_ct_states.ROOT))
        ] == mix.ce_structure.sha(k)
    assert data["observation"]["metadata"]["channel"] == "absorption onset"
    assert states["wall_s"] > 0 and data["wall_s"] > 0
    for j, (r, s) in enumerate(zip(data["results"], states["results"], strict=True)):
        assert r["constrained"] == s["constrained"] == bool(j)
        assert s["n_roots"] == 96 and s["environment"]["stationary"]["electrons"] == 106
        assert s["response_residual_Ha"] < 1e-8 and s["response_metric_error"] < 1e-10
        assert [p["size"] for p in r["panels"]] == [2, 3]
        for i, x in enumerate(s["endpoints"]):
            assert max(x["orbital_Ha"], x["particle_Ha"]) < 1e-8
            assert x["coefficient_Ha"] < 1e-9
            assert abs(x["energy_eV"] - r["separate_eV"][i]) < 1e-7
            np.testing.assert_allclose(x["mu_au"], r["mu_au"][i], atol=1e-9, rtol=0)
        for panel in r["panels"]:
            m = panel["size"]
            metric = np.array(panel["metric"])
            assert np.linalg.eigvalsh(metric)[0] > 0
            assert 0.5 < metric[0, 1] < 0.7
            for field in ("frozen", "ensemble"):
                job = panel[field]
                assert (
                    max(job["metric_error"], job["residual_Ha"], job["closure_au2"])
                    < 1e-10
                )
                roots = job["roots"]
                c = np.array([x["coefficients"] for x in roots]).T
                np.testing.assert_allclose(
                    c.T @ metric @ c, np.eye(m), atol=1e-10, rtol=0
                )
                h = np.array(job["hamiltonian_Ha"])
                energies = np.array([x["energy_eV"] for x in roots]) / mix.HARTREE_EV
                np.testing.assert_allclose(
                    h @ c, metric @ c * energies, atol=1e-10, rtol=0
                )
                mu = c.T @ np.array(r["mu_au"][:m])
                np.testing.assert_allclose(
                    2 * energies * np.sum(mu**2, axis=1) / 3,
                    [x["oscillator_strength"] for x in roots],
                    atol=1e-12,
                    rtol=0,
                )
                assert roots[0]["bright_ct"] and roots[0]["ct_singles_weight"] > 0.5
                assert abs(roots[0]["interference_f"]) > 1e-8
        assert (
            r["panels"][1]["frozen"]["roots"][0]["energy_eV"]
            <= r["panels"][0]["frozen"]["roots"][0]["energy_eV"]
        )


def test_coherent_dipoles_under_configuration_rephasing():
    b = np.array([[1.0, -0.4], [-0.4, 1.0]])
    h = np.array([[0.16, 0.07], [0.07, 0.22]])
    q = np.zeros((2, 2, 0))
    singles = np.arange(8, dtype=float).reshape(2, 2, 2) * 0.01
    mu = np.array([[0.3, 0.2, 0.4], [-0.1, 0.2, 0.6]])
    proj = (np.eye(2), np.eye(2), np.eye(4))
    a = mix._solve(b, h, q, singles, mu, *proj)
    sign = np.diag([-1.0, 1.0])
    w = mix._solve(
        sign @ b @ sign,
        sign @ h @ sign,
        q,
        np.einsum("ia,ajk->ijk", sign, singles),
        sign @ mu,
        *proj,
    )
    for i, j in zip(a["roots"], w["roots"], strict=True):
        for key in (
            "energy_eV",
            "interference_f",
            "oscillator_strength",
            "overlap2",
            "singles_weight",
        ):
            np.testing.assert_allclose(i[key], j[key], atol=1e-12, rtol=0)
        assert abs(i["interference_f"]) > 1e-5
    broken = mix._solve(b, h, q, singles, sign @ mu, *proj)
    assert (
        abs(
            a["roots"][0]["oscillator_strength"]
            - broken["roots"][0]["oscillator_strength"]
        )
        > 1e-4
    )
