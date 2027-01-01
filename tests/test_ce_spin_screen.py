"""Spin-orbital antisymmetry, time order and TDHF mode controls."""

import json
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_spin_screen as spin


@pytest.fixture(scope="module")
def molecule():
    pytest.importorskip("pyscf")
    from pyscf import ao2mo, gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(atom="O 0 0 0; H .9 .4 .2; H -.6 .7 .1", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run(conv_tol=1e-13, conv_tol_grad=1e-10)
        n = mol.nao
        eri = ao2mo.kernel(mf.with_df.get_eri(), mf.mo_coeff, compact=False).reshape(
            (n,) * 4
        )
        yield mf, eri


def _spin_orbitals(mf, eri, x, bare):
    """Doubled spin-orbital RPA, two antisymmetric vertices and external spin up."""
    from scipy.linalg import eigh

    occ, vir = [np.flatnonzero(k) for k in (mf.mo_occ > 0, mf.mo_occ == 0)]
    ph = list(product(occ, (0, 1), vir, (0, 1)))
    delta = np.diag([mf.mo_energy[a] - mf.mo_energy[i] for i, si, a, sa in ph])
    n = len(ph)
    aop = delta.copy()
    bop = np.zeros_like(delta)
    if not bare:
        for p, (i, si, a, sa) in enumerate(ph):
            for q, (j, sj, b, sb) in enumerate(ph):
                j0 = eri[i, a, j, b] * (si == sa and sj == sb)
                aop[p, q] += j0 - eri[i, j, a, b] * (si == sj and sa == sb)
                bop[p, q] += j0 - eri[i, b, a, j] * (si == sb and sa == sj)
    # h u = w eta u. Solve eta u = z h u, then w=1/z
    eta = np.diag(np.r_[np.ones(n), -np.ones(n)])
    h = np.block([[aop, bop], [bop, aop]])
    z, u = eigh(eta, h)
    w = 1 / z[z > 0]
    X, Y = np.split(u[:, z > 0] * np.sqrt(w), 2)
    out = np.zeros((len(vir), len(vir)))
    for b, sb in product(range(len(mf.mo_energy)), (0, 1)):
        holes = bool(mf.mo_occ[b])
        leg = np.zeros((len(vir), n))
        leg_t = leg.copy()
        for j, (i, si, a, sa) in enumerate(ph):
            v = eri[vir, b, i, a] * (sb == 0 and si == sa)
            kh = eri[vir, i, b, a] * (si == 0 and sa == sb)
            kp = eri[vir, a, b, i] * (sa == 0 and si == sb)
            leg[:, j] = v - (kh if holes else kp)
            leg_t[:, j] = v - (kp if holes else kh)
        forward = leg @ X + leg_t @ Y
        pole = mf.mo_energy[b] + (-w if holes else w)
        out += 0.5 * (forward / (x - pole)) @ forward.T
    return out


@pytest.mark.parametrize("bare", [True, False])
def test_spin_recoupling_weak_and_finite(molecule, bare):
    mf, eri = molecule
    c = mf.mo_coeff[:, mf.mo_occ == 0]
    rot = np.array([[0.8, -0.6], [0.6, 0.8]])
    x = -0.19

    def scaled(lam):
        trial = copy(mf)
        trial.with_df = copy(mf.with_df)
        trial.with_df._cderi = np.vstack(list(mf.with_df.loop())) * np.sqrt(lam)
        terms, info = spin._clamped(trial, c @ rot, None)
        assert info["per_spin_pole_count"] == 70
        poles, v = spin._paired(*terms)
        assert len(poles) == 140
        pos, d, k = terms[:3]
        cross = (d / (x - pos)) @ (d + k).T
        return np.stack([(v / (x - poles)) @ v.T, (cross + cross.T) / 2]) / lam**2

    actual, signed = 2 * scaled(5e-6) - scaled(1e-5) if bare else scaled(1.0)
    if bare:
        # Both ways of counting the 2p1h and 2h1p pairs must reduce to
        # the same second-order self-energy for a complete internal space.
        np.testing.assert_allclose(actual, signed, atol=3e-11, rtol=0)
    else:
        assert np.max(abs(actual - signed)) > 1e-5
    expected = _spin_orbitals(mf, eri, x, bare)
    assert abs(expected[0, 1]) > 1e-5
    np.testing.assert_allclose(actual, rot.T @ expected @ rot, atol=3e-11, rtol=0)


def test_incomplete_triplet_rejected():
    x = np.ones((2, 3))
    w = np.array([-0.4, 0.4, 0.6])
    with pytest.raises(ValueError, match="inconsistent"):
        spin._paired(w, x, x, w[:-1], x[:, :-1])


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    db = tmp_path_factory.mktemp("spin") / "lab.sqlite"
    d = json.loads(Path(spin.__file__).with_suffix(".json").read_bytes())
    assert d["studies"] == dict(
        paterek=spin.ce_efg.build(db), zapadlik=spin.ce_mg.read(db)
    )
    return d, spin.ce_vertex.score(d["ion"], db)


def test_matching_and_scoring(record):
    d, obs = record
    ref = json.loads(spin.BASE.read_bytes())
    assert spin.ce_speed.check_ion(d["ion"], ref["ion"]) == d["check_ion"]
    assert d["wall_s"] > d["through_ground_and_gw_s"] > 0
    assert d["load_ok"] == (max(d["load"]) < 16)
    for path in (spin.BASE, Path(spin.__file__).resolve()):
        key = str(path.relative_to(spin.BASE.parents[2]))
        assert d["source"]["sha256"][key] == spin.ce_structure.sha(path)
    assert d["source"]["outer_response"] == "clamped at RHF"
    for part in ("cluster", "ghost"):
        a = d[part]["reference"]
        b = ref[part]["reference"]
        assert a["basis_sha256"] == b["basis_sha256"]
        assert abs(a["energy_Ha"] - b["energy_Ha"]) < 1e-9
    for key in ("static", "dynamic", "vertex"):
        a = d["ghost"]["spaces"][key]
        b = ref["ghost"]["spaces"][key + "36"]
        np.testing.assert_allclose(a["levels_Ha"], b["levels_Ha"], atol=1e-10, rtol=0)
        if key != "static":
            np.testing.assert_allclose(a["residue"], b["residue"], atol=1e-9, rtol=0)
    for k, tol in (("bands_cm1", 1e-6), ("oscillator_strength", 1e-10)):
        np.testing.assert_allclose(
            d["bands"]["static"][k], ref["bands"]["static36"][k], atol=tol, rtol=0
        )
    for y in d["bands"].values():
        assert y["min_d_weight"] > 0.5 and y["max_ground_d_weight"] < 0.5
        assert len(y["bands_cm1"]) == len(y["oscillator_strength"]) == 5
        assert min(y["oscillator_strength"]) >= 0
        scores = spin.ce_precision.score(y["bands_cm1"], obs, d["studies"])
        assert scores == {k: y[k] for k in scores}


def test_complete_electronic_spin_modes(record):
    d, _ = record
    for key, ph in (("cluster", 6360), ("ghost", 2080)):
        end = d[key]
        m = end["response"]
        assert (m["n_ph"], m["n_internal"]) == (ph, 173)
        assert m["per_spin_pole_count"] == ph * 173
        assert m["static_error_Ha"] < 1e-10 and m["offblock"] < 1e-9
        for sector in ("singlet", "triplet"):
            blocks = [x for x in m["blocks"] if x["spin"] == sector]
            assert sum(x["size"] for x in blocks) == ph
            assert max(x["residual"] for x in blocks) < 1e-8
            assert min(x["min_Ha"] for x in blocks) > 0
        for kind in ("dynamic", "vertex", "paired"):
            y = end["spaces"][kind]
            assert len(y["energies_Ha"]) == len(y["residue"]) == 12
            assert 0 < min(y["residue"]) <= max(y["residue"]) <= 1 + 1e-10
            assert y["min_low_norm2"] > 0.5 and y["min_margin_Ha"] > 0
            assert y["gap_Ha"] == m["gap_st_Ha" if kind == "paired" else "gap_s_Ha"]
            assert max(y["residual_Ha"]) < 1e-12
            if kind != "dynamic":
                assert y["augmented_metric_error"] < 1e-8


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="the positive spin-paired approximation overestimates both bands",
)
def test_spin_crystal_positions(record):
    y = record[0]["bands"]["paired"]
    assert (
        max(
            abs(v)
            for key in ("yag-xu-2007", "yag-assylbayev-2025", "paterek")
            for v in y[key]["relative"]
        )
        < 0.01
    )
