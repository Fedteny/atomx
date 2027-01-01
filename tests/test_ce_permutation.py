"""Full spin-orbital exchange without singlet/triplet recoupling."""

import json
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_permutation as perm


@pytest.fixture(scope="module")
def molecule():
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
        eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False).reshape(
            (mol.nao,) * 4
        )
        yield mf, eri


def _explicit(mf, eri, x, bare):
    """Spin-orbital metric-pencil solve, then explicit swap of *both* indices."""
    from scipy.linalg import eigh

    occ, vir = [np.flatnonzero(k) for k in (mf.mo_occ == 2, mf.mo_occ == 0)]
    no, nv = len(occ), len(vir)
    ph = list(product(occ, (0, 1), vir, (0, 1)))
    npair = len(ph)
    aop = np.diag([mf.mo_energy[a] - mf.mo_energy[i] for i, _, a, _ in ph])
    bop = np.zeros_like(aop)
    if not bare:
        for p, (i, si, a, sa) in enumerate(ph):
            for q, (j, sj, b, sb) in enumerate(ph):
                j0 = eri[i, a, j, b] * (si == sa and sj == sb)
                aop[p, q] += j0 - eri[i, j, a, b] * (si == sj and sa == sb)
                bop[p, q] += j0 - eri[i, b, a, j] * (si == sb and sa == sj)
    eta = np.diag(np.r_[np.ones(npair), -np.ones(npair)])
    h = np.block([[aop, bop], [bop, aop]])
    z, waves = eigh(eta, h)
    omega = 1 / z[z > 0]
    X, Y = np.split(waves[:, z > 0] * np.sqrt(omega), 2)
    d, r = eigh(X.T @ X)
    orient = X @ (r / np.sqrt(d)) @ r.T
    result = {}
    for name in ("paired", "projected", "charge"):
        pieces = []
        for holes, spectators in ((True, occ), (False, vir)):
            signed = np.empty((nv, len(spectators), 2, npair))
            for k, b in enumerate(spectators):
                for sb in (0, 1):
                    vertex = np.empty((nv, npair))
                    reverse = np.empty_like(vertex)
                    for j, (i, si, a, sa) in enumerate(ph):
                        direct = eri[vir, b, i, a] * (sb == 0 and si == sa)
                        kh = eri[vir, i, b, a] * (si == 0 and sa == sb)
                        kp = eri[vir, a, b, i] * (sa == 0 and si == sb)
                        if name == "charge":
                            vertex[:, j] = reverse[:, j] = 2 * direct
                        else:
                            vertex[:, j] = direct - (kh if holes else kp)
                            reverse[:, j] = direct - (kp if holes else kh)
                    signed[:, k, sb] = (vertex @ X + reverse @ Y) / np.sqrt(2)
            if name != "paired":
                U = (signed @ orient.T).reshape(nv, len(spectators), 2, no, 2, nv, 2)
                exchanged = (
                    U.transpose(0, 3, 4, 1, 2, 5, 6)
                    if holes
                    else U.transpose(0, 5, 6, 3, 4, 1, 2)
                )
                signed = ((U - exchanged) / 2).reshape(signed.shape) @ orient
            pole = mf.mo_energy[spectators, None] + (-omega if holes else omega)
            a = (signed / (x - pole[:, None, :])).reshape(nv, -1)
            pieces.append(a @ signed.reshape(nv, -1).T)
        result[name] = np.stack(pieces)
    return result


def _calc(mf, frac, x):
    trial = copy(mf)
    trial.with_df = copy(mf.with_df)
    trial.with_df._cderi = np.vstack(list(mf.with_df.loop())) * np.sqrt(frac)
    rot = np.array([[0.8, -0.6], [0.6, 0.8]])
    c = mf.mo_coeff[:, mf.mo_occ == 0]
    poles, vectors, report, _ = perm._response(trial, c @ rot, None)
    assert len(poles) == 140 and report["no"] == 5
    lo, hi = report["gap_Ha"]

    def evaluate(leg):
        values = []
        for take in (poles <= lo, poles >= hi):
            q = rot @ leg[:, take]
            values.append((q / (x - poles[take])) @ q.T / frac**2)
        return np.stack(values)

    return {k: evaluate(q) for k, q in vectors.items()}


@pytest.mark.parametrize("bare", [True, False])
def test_independent_full_spin_frame_and_both_time_orders(molecule, bare):
    mf, eri = molecule
    x = -0.19
    expected = _explicit(mf, eri, x, bare)
    if bare:
        a = _calc(mf, 5e-6, x)
        b = _calc(mf, 1e-5, x)
        actual = {k: 2 * a[k] - b[k] for k in a}
    else:
        actual = _calc(mf, 1, x)
    for key, ref in expected.items():
        assert np.max(abs(ref[:, 0, 1])) > 1e-6
        np.testing.assert_allclose(actual[key], ref, atol=3e-11, rtol=0)
        if bare:
            np.testing.assert_allclose(
                actual[key], actual["paired"], atol=3e-11, rtol=0
            )
    if not bare:
        assert np.max(abs(actual["projected"] - actual["paired"])) > 1e-7
        assert np.max(abs(actual["projected"] - actual["charge"])) > 1e-5


def test_polar_covariance_and_incomplete_metric():
    rng = np.random.default_rng(27)
    a, b, r, t = [np.linalg.qr(rng.normal(size=(5, 5)))[0] for _ in range(4)]
    d = np.exp(np.linspace(-1.0, 1.0, 5))
    p = (a * d) @ b.T
    q = (a / d) @ b.T
    u, report = perm._isometry(p, q)
    assert report["min_forward_singular"] == pytest.approx(1.0)
    np.testing.assert_allclose(u, a @ b.T, atol=2e-14, rtol=0)
    v, _ = perm._isometry(r @ p @ t, r @ q @ t)
    np.testing.assert_allclose(v, r @ u @ t, atol=2e-14, rtol=0)
    with pytest.raises(ArithmeticError, match="particle-hole metric"):
        perm._isometry(p, 0.98 * q)
    with pytest.raises(ValueError, match="complete real"):
        perm._isometry(p[:, :-1], q[:, :-1])
    with pytest.raises(ValueError, match="complete real"):
        perm._isometry(p.astype(complex), q)


def test_idempotence_and_diagonal_pauli_exclusion():
    rng = np.random.default_rng(798)
    trial = rng.normal(size=(2, 3, 7, 3, 4))
    np.testing.assert_allclose(
        perm._exchange(perm._exchange(trial)), trial, atol=1e-14, rtol=0
    )
    p, report = perm._project(trial)
    np.testing.assert_allclose(perm._exchange(p), -p, atol=1e-14, rtol=0)
    np.testing.assert_allclose(perm._project(p)[0], p, atol=1e-14, rtol=0)
    # Both members up and equal spatial labels vanish, while opposite
    # spins occupying the same spatial orbital remain physical.
    same = p[0] + p[1] / np.sqrt(3.0)
    opposite = p[0] - p[1] / np.sqrt(3.0)
    for sub, axis, kind in ((slice(None, 3), 2, "2h1p"), (slice(3, None), 3, "2p1h")):
        diag = same[:, sub].diagonal(axis1=1, axis2=axis)
        assert np.max(abs(diag)) < 1e-14
        assert np.linalg.norm(opposite[:, sub].diagonal(axis1=1, axis2=axis)) > 0.1
        assert 0 < report[kind]["discarded_fraction"] < 1
        assert report[kind]["closure_error"] < 1e-12
    with pytest.raises(ValueError, match="spectator"):
        perm._project(trial[:, :, :-1])
    with pytest.raises(ValueError, match="spin channels"):
        perm._exchange(trial[:1])


def test_complete_mode_sector_transport():
    rng = np.random.default_rng(374)
    v = rng.normal(size=(2, 3, 5, 6))
    blocks = []
    for spin, parity in product((0, 1), repeat=2):
        idx = np.arange(parity, 6, 2)
        u = np.linalg.qr(rng.normal(size=(len(idx), len(idx))))[0]
        blocks.append((spin, idx, u))
    rotated = perm._map(v, blocks)
    y = perm._map(rotated, blocks, inverse=True)
    np.testing.assert_allclose(y, v, atol=3e-15, rtol=0)


def test_finite_tda_limit(molecule, monkeypatch):
    mf, _ = molecule

    # Remove the backward electronic coupling at fixed finite forward
    # Hamiltonian. The direct singlet kernel contributes 2J to A. The
    # ordinary triplet transformation in _response drops 4J from A+B.
    # Construct the equivalent TDA solve for each spin after that step.
    def solve(plus, minus, coupling, stiffness):
        a = (plus + minus) / 2
        w, p = np.linalg.eigh(a)
        assert min(w) > 0
        return w, p, p, np.empty((0, len(w))), 0.0

    monkeypatch.setattr(perm.ce_modes, "solve", solve)
    _, v, report, _ = perm._response(mf, mf.mo_coeff[:, mf.mo_occ == 0], None)
    for key in ("projected", "charge"):
        np.testing.assert_allclose(v[key], v["paired"], atol=1e-13, rtol=0)
    for kind in ("2p1h", "2h1p"):
        assert report["projection"]["projected"][kind]["discarded_fraction"] < 1e-24


@pytest.fixture(scope="module")
def stored():
    return json.loads(Path(perm.__file__).with_suffix(".json").read_bytes())


def test_archived_reference_and_samples(stored, tmp_path):
    db = tmp_path / "film.sqlite"
    labels = perm.ce_film.build(db)
    studies = dict(
        film=labels, paterek=perm.ce_efg.read(db), zapadlik=perm.ce_mg.read(db)
    )
    assert stored["studies"] == studies
    assert stored["source"]["outer_response"] == "clamped at RHF"
    assert stored["load_ok"] == (max(stored["load"]) < 16)
    assert stored["wall_s"] > stored["through_ground_and_gw_s"] > 0
    ref = json.loads(perm.BASE.read_bytes())
    assert stored["check_ion"] == perm.ce_speed.check_ion(stored["ion"], ref["ion"])
    obs = perm.ce_vertex.score(stored["ion"], db)
    for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        np.testing.assert_allclose(
            stored["bands"]["paired"][k], ref["bands"]["paired"][k], rtol=0, atol=tol
        )
    for row in stored["bands"].values():
        assert len(row["bands_cm1"]) == 5 and len(row["oscillator_strength"]) == 5
        assert min(row["oscillator_strength"]) > 0
        assert row["min_d_weight"] > 0.5 and row["max_ground_d_weight"] < 0.5
        scores = perm.ce_precision.score(row["bands_cm1"], obs, studies)
        assert {k: row[k] for k in scores} == scores
    for name in (perm.__file__, perm.ce_pauli_bound.__file__, perm.BASE):
        key = str(Path(name).resolve().relative_to(perm.BASE.parents[2]))
        assert stored["source"]["sha256"][key] == perm.ce_structure.sha(name)


@pytest.mark.parametrize("name,no", [("cluster", 53), ("ghost", 13)])
def test_archived_projectors_and_bounds(stored, name, no):
    ref = json.loads(perm.BASE.read_bytes())[name]
    actual = stored[name]
    assert actual["reference"]["basis_sha256"] == ref["reference"]["basis_sha256"]
    assert abs(actual["reference"]["energy_Ha"] - ref["reference"]["energy_Ha"]) < 1e-9
    report = actual["response"]
    assert (report["no"], report["nv"]) == (no, 173 - no)
    assert report["poles"] == 2 * 173 * no * (173 - no)
    assert report["estimated_workspace_bytes"] < 12 * 1024**3
    assert report["offblock"] < 1e-9
    for spin in perm.SPINS:
        blocks = [d for d in report["blocks"] if d["spin"] == spin]
        assert sum(b["n_ph"] for b in blocks) == no * (173 - no)
        assert max(b["residual"] for b in blocks) < 1e-8
        assert max(b["metric_error"] for b in blocks) < 1e-9
        assert max(b["orthogonality_error"] for b in blocks) < 1e-10
        assert min(b["min_forward_singular"] for b in blocks) >= 1 - 1e-9
    for key, space in actual["spaces"].items():
        assert len(space["residue"]) == len(space["energies_Ha"]) == 12
        assert 0 < min(space["residue"]) <= max(space["residue"]) <= 1
        assert max(space["residual_Ha"]) < 1e-12 and space["min_margin_Ha"] > 0
        assert space["augmented_metric_error"] < 1e-8
        if key == "paired":
            np.testing.assert_allclose(
                space["energies_Ha"],
                ref["spaces"][key]["energies_Ha"],
                rtol=0,
                atol=1e-10,
            )
            continue
        proj = report["projection"][key]
        assert proj["rotation_error"] < 1e-10
        for order in ("2p1h", "2h1p"):
            p = proj[order]
            assert 0 < p["discarded_fraction"] < 1
            assert 0 < p["weight_after_Ha2"] < p["weight_before_Ha2"]
            assert max(p["closure_error"], p["exchange_residual"]) < 1e-11
        bound = space["internal_bound"]
        assert max(bound["residual"], bound["orthogonality_error"]) < 1e-10
        for branch in ("holes", "particles"):
            b = bound[branch]
            assert min(b["forbidden_tail_norm2"]) > 0
            assert min(b["min_Ha"]) > 0
            assert np.all(np.subtract(b["max_Ha"], b["min_Ha"]) >= 0)
        for side, left, right in (("lower", "min", "max"), ("upper", "max", "min")):
            values = np.subtract(
                bound["particles"][left + "_Ha"], bound["holes"][right + "_Ha"]
            )
            np.testing.assert_array_equal(bound[side + "_Ha"], values)


@pytest.mark.parametrize("key", ["projected", "charge"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="SVP endpoint projection retains a large blue shift",
)
def test_experimental_bands(stored, key):
    row = stored["bands"][key]
    assert all(
        max(map(abs, row[sample]["relative"])) <= 0.01
        for sample in ("yag-xu-2007", "yag-assylbayev-2025", "paterek")
    )
