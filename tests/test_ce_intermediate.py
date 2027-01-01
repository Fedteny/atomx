"""Explicit spin strings and an independent constrained Hermitian diagonalization."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_intermediate as im


def projected(no, nv, holes, blocks):
    # With m_s=+1/2 the allowed strings are uuu, udd, ddu. Swapping
    # equal particle species interchanges the latter two strings.
    basis = np.array([[1, 1], [1, -1], [0, 2]]) / np.sqrt([2, 6])
    spin = basis.T @ basis[[0, 2, 1]]
    ns = no if holes else nv
    idx = np.arange(ns * no * nv).reshape(ns, no, nv)
    swap = idx.swapaxes(0, 1 if holes else 2).ravel()
    exchange = np.kron(spin, np.eye(idx.size)[swap])
    rotation = np.zeros_like(exchange)
    for k, ix, u in blocks:
        for b in range(ns):
            take = (k * ns + b) * no * nv + ix
            rotation[np.ix_(take, take)] = u
    return rotation.T @ ((np.eye(len(exchange)) - exchange) / 2) @ rotation


def model():
    rng = np.random.default_rng(5)
    no, nv = 2, 3
    m = no + nv
    h = np.diag([-0.38, -0.2, 0.52, 0.76])
    a = rng.normal(size=h.shape)
    h += 0.021 * (a + a.T)
    eps = np.r_[-0.8, -0.51, 0.16, 0.61, 0.96]
    w = rng.uniform(0.7, 1.8, (2, no * nv))
    p = eps[None, :, None] + np.sign(eps)[None, :, None] * w[:, None, :]
    blocks = []
    for k in (0, 1):
        for begin in (0, 1):
            ix = np.arange(begin, no * nv, 2)
            u = np.linalg.qr(rng.normal(size=(len(ix), len(ix))))[0]
            blocks.append((k, ix, u))
    v = rng.normal(scale=0.035, size=(len(h), 2, m, no * nv))
    reduced = []
    for side, sl in ((True, slice(None, no)), (False, slice(no, None))):
        pi = projected(no, nv, side, blocks)
        group = v[:, :, sl]
        projected_leg = group.reshape(len(h), -1) @ pi
        group[:] = projected_leg.reshape(group.shape)
        e, x = np.linalg.eigh(pi)
        assert np.sum(e > 0.5) == len(pi) // 2
        u = x[:, e > 0.5]
        reduced.append((u.T @ (p[:, sl].ravel()[:, None] * u), projected_leg @ u, pi))
    return h, p.ravel(), v.reshape(len(h), -1), blocks, reduced


def test_explicit_spin_restriction_and_roots():
    h, p, v, blocks, reduced = model()
    with ThreadPoolExecutor(2) as pool:
        branches = [im.Branch(2, 3, blocks, p, v, k, pool) for k in (True, False)]
        for b, (_, _, pi) in zip(branches, reduced, strict=True):
            eye = np.eye(b.dim)
            m = b.modes(eye).transpose(1, 0, 2, 3).reshape(b.dim, -1)
            np.testing.assert_allclose(m.T @ m, pi, atol=2e-15, rtol=0)
            np.testing.assert_allclose(m @ m.T, eye, atol=2e-15, rtol=0)
            np.testing.assert_allclose(
                b.apply(eye), (m * b.poles.ravel()) @ m.T, atol=1e-14, rtol=0
            )
        eff, frame, r = im.solve(h, branches, n=2)
    (dh, bh, _), (dp, bp, _) = reduced
    z = np.zeros((len(dh), len(dp)))
    mat = np.block([[h, bh, bp], [bh.T, dh, z], [bp.T, z.T, dp]])
    e, u = np.linalg.eigh(mat)
    x = e[len(dh) : len(dh) + 2]
    center = u[: len(h), len(dh) : len(dh) + 2]
    np.testing.assert_allclose(x, r["energies_Ha"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.sum(center**2, axis=0), r["residue"], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(np.linalg.eigvalsh(eff), x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        frame @ frame.T, center @ np.linalg.pinv(center), rtol=0, atol=1e-12
    )
    naive = np.block([[h, v], [v.T, np.diag(p)]])
    e0 = np.linalg.eigvalsh(naive)[np.sum(p < 0) : np.sum(p < 0) + 2]
    assert max(abs(e0 - x)) > 1e-5


def test_reject_nonphysical_pole_and_leg():
    h, p, v, blocks, _ = model()
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError, match="missing"):
            im.Branch(2, 3, blocks[:-1], p, v, True, pool)
        with pytest.raises(ValueError, match="missing"):
            im.Branch(2, 3, blocks + [blocks[0]], p, v, True, pool)
        q = p.copy()
        q[5] += 0.001
        with pytest.raises(ValueError, match="nonadditive"):
            im.Branch(2, 3, blocks, q, v, True, pool)
        bad = v.copy()
        bad[0, 0] += 0.1
        with pytest.raises(ArithmeticError, match="antisymmetric"):
            im.Branch(2, 3, blocks, p, bad, True, pool)
        with pytest.raises(ValueError, match="real"):
            im.Branch(2, 3, blocks, p, v.astype(complex), True, pool)
        b = [im.Branch(2, 3, blocks, p, v, k, pool) for k in (True, False)]
        with pytest.raises(ValueError, match="orders"):
            im.solve(h, b[::-1], n=2)
        with pytest.raises(ArithmeticError, match="converge"):
            im.solve(h, b, n=2, maxiter=1)


def test_variational_sign_and_inactive_constraint():
    """At fixed x, internal restriction adds to the particle component and
    subtracts from the hole component. Degenerate propagators commute with Pi."""
    _, p, v, blocks, reduced = model()
    with ThreadPoolExecutor(1) as pool:
        for k, holes in enumerate((True, False)):
            branch = im.Branch(2, 3, blocks, p, v, holes, pool)
            d, x, _ = reduced[k]
            direct = x @ np.linalg.solve(-d, x.T)
            diff = direct - branch.end_sigma(0.0)
            assert np.linalg.eigvalsh(diff * (-1 if holes else 1)).min() > 1e-7
            assert np.linalg.norm(diff - np.diag(diff.diagonal())) > 1e-6
            # Saturating limit for both spin channels in both time orders.
            flat = im.Branch(2, 3, blocks, np.sign(p), v, holes, pool)
            z = flat.apply(np.eye(flat.dim))
            np.testing.assert_allclose(
                flat.leg @ np.linalg.solve(-z, flat.leg.T),
                flat.end_sigma(0.0),
                rtol=0,
                atol=1e-15,
            )


def test_mode_gauge():
    h, p, v, blocks, _ = model()
    rng = np.random.default_rng(9)
    signs = rng.choice([-1.0, 1.0], (2, 6))
    rotated = [(s, i, u * signs[s, i]) for s, i, u in blocks]
    changed = (v.reshape(len(v), 2, 5, 6) * signs[:, None, :]).reshape(v.shape)
    with ThreadPoolExecutor(2) as pool:
        out = []
        for m, w in ((blocks, v), (rotated, changed)):
            b = [im.Branch(2, 3, m, p, w, k, pool) for k in (True, False)]
            out.append(im.solve(h, b, n=2))
    for l, r in zip(*[a[:2] for a in out], strict=True):
        np.testing.assert_allclose(l, r, atol=1e-12, rtol=0)
    for name in ("energies_Ha", "residue", "particle_tail_norm2", "hole_tail_norm2"):
        np.testing.assert_allclose(out[0][2][name], out[1][2][name], atol=1e-12, rtol=0)


@pytest.fixture(scope="module", params=("charge", "projected"))
def archive(request):
    suffix = "" if request.param == "charge" else "_pair"
    file = Path(im.__file__).with_name(f"ce_intermediate{suffix}.json")
    d = json.loads(file.read_bytes())
    assert d["source"]["source_leg"] == request.param
    return d


def test_archived_roots(archive):
    d = archive
    old = json.loads(im.frames.BASE.read_bytes())
    leg = d["source"]["source_leg"]
    assert d["frame"]["gas"]["ns"] == 120
    assert d["frame"]["source"]["affinity"] == d["source"]["affinity"]
    assert d["total_stage_s"] == pytest.approx(
        d["frame"]["wall_s"] + d["solve_and_score_s"]
    )
    assert d["load_ok"] == (max(d["load"] + d["frame"]["load"]) < 16)
    assert max(d["frame"]["parent_peak_rss_KiB"], d["solver_peak_rss_KiB"]) < 19 * 2**20
    for key, no, nv in (("ghost", 13, 160), ("cluster", 53, 120)):
        record = d["frame"]["endpoints"][key]
        r = d["roots"][key]
        check = old[key]["spaces"][leg]
        assert (
            record["reference"]["basis_sha256"] == old[key]["reference"]["basis_sha256"]
        )
        assert max(record["controls"][leg]["residual_Ha"]) < 1e-10
        assert r["branch_dimensions"] == [no * no * nv, no * nv * nv]
        assert 2 * sum(r["branch_dimensions"]) == record["response"]["poles"]
        assert r["trial_budget_bytes"] < 7 * 2**30
        assert r["lower_surrogate_margin_Ha"] > 1e-8
        assert max(r["source_leak_Ha"]) < 1e-9
        assert r["iterations"][-1]["max_residual_Ha"] < 3e-13
        assert r["augmented_metric_error"] < 1e-9 and max(r["residual_Ha"]) < 1e-12
        assert min(r["principal_cos2"]) > 0.5
        assert len(r["energies_Ha"]) == 12
        assert min(np.diff(r["energies_Ha"])) > 2 * max(r["residual_Ha"])
        assert r["control_energies_Ha"] == check["energies_Ha"]
        assert r["control_residue"] == check["residue"]
        weight = np.asarray(r["residue"])
        assert np.all((weight > 0) & (weight <= 1))
        np.testing.assert_allclose(
            weight + np.asarray(r["particle_tail_norm2"]) + r["hole_tail_norm2"],
            1,
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_allclose(
            weight, np.diag(r["center_gram"]), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            r["delta_Ha"],
            np.subtract(r["energies_Ha"], check["energies_Ha"]),
            rtol=0,
            atol=1e-12,
        )
        bounds = check["internal_bound"]
        x = r["fixed_direction"]
        assert np.all(np.subtract(bounds["upper_Ha"], x["lower_Ha"]) >= -1e-11)
        assert np.all(np.subtract(x["upper_Ha"], bounds["lower_Ha"]) >= -1e-11)
        assert np.all(np.subtract(x["upper_Ha"], x["lower_Ha"]) >= 0)


def test_replay_signed_optics(archive):
    pytest.importorskip("pyscf")
    fields = {
        name: {
            k: (np.array(r["matrices_Ha"][k]), np.array(r["dipoles_au"][k]))
            for k in ("control", "constrained")
        }
        for name, r in archive["roots"].items()
    }
    bands = im.build_bands(fields, np.array(archive["frame"]["diag_Ha"]))
    for k, b in bands.items():
        im.ce_survey._delta(b, archive["bands"][k])
    old = json.loads(im.frames.BASE.read_bytes())
    im.ce_survey._delta(bands["control"], old["bands"][archive["source"]["source_leg"]])
    assert (
        max(
            abs(
                np.subtract(
                    bands["constrained"]["bands_cm1"], bands["control"]["bands_cm1"]
                )
            )
        )
        > 1
    )
    assert min(bands["constrained"]["oscillator_strength"]) > 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Constrained static-bath vertex remains too blue",
)
def test_sample_agreement(archive):
    b = archive["bands"]["constrained"]
    assert all(
        max(map(abs, b[k]["relative"])) <= 0.01
        for k in ("yag-xu-2007", "yag-assylbayev-2025", "paterek", "film", "zapadlik")
    )
