"""Verify signed TDHF exchange, the bath source, Kramers weights and observations."""

import json

import numpy as np
import pytest

from atomx.constants import BOLTZMANN_EV, HARTREE_CM1, HARTREE_EV
from docs.branch_physics import ce_light as light
from docs.branch_physics import ce_light_run as run
from scripts.experimental_sources import ce_absorbance


def close(x, y, atol=2e-13):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


def factors(seed=712):
    rng = np.random.default_rng(seed)
    no, nv, ns = 5, 9, 12
    labels = rng.permutation(np.arange(no + nv)) % 4
    perms = labels[:, None] ^ labels
    b = rng.normal(size=(ns, no + nv, no + nv)) * 0.025
    b = (b + b.swapaxes(1, 2)) * (perms == np.arange(ns)[:, None, None] % 4)
    active = np.linalg.qr(rng.normal(size=(nv, 5)))[0].T
    gaps = rng.uniform(0.6, 1.4, size=(no, nv))
    d = dict(oo=b[:, :no, :no], ov=b[:, :no, no:], vv=b[:, no:, no:], active=active)
    return d, labels, gaps, np.einsum("pij,pkl->ijkl", b, b)


def test_full_coulomb_tensor_and_nonsymmetric_fock():
    data, labels, gap, eri = factors()
    no, nv = gap.shape
    i, v = slice(None, no), slice(no, None)
    sectors = [light.Sector(labels, gap, k) for k in range(4)]
    close(np.sort(np.concatenate([s.indices for s in sectors])), np.arange(no * nv))
    j = eri[i, v, i, v].reshape(gap.size, -1)
    k = eri[i, i, v, v].transpose(0, 2, 1, 3).reshape(j.shape)
    l = eri[i, v, i, v].transpose(0, 3, 2, 1).reshape(j.shape)
    direct = [s.columns(data["ov"]).T @ s.columns(data["ov"]) for s in sectors]
    for line in sectors:
        p, m = light.blocks(line, sectors, direct, data["oo"], data["vv"])
        sl = np.ix_(line.indices, line.indices)
        close(p, np.diag(line.gap) + (4 * j - k - l)[sl])
        close(m, np.diag(line.gap) + (l - k)[sl])
    rng = np.random.default_rng(824)
    z, m = rng.normal(size=(2, no, nv))
    x, y, h, exchange = light.contract(data, z, m)
    dm = np.zeros((len(labels),) * 2)
    dm[i, v], dm[v, i] = z - m, (z + m).T
    a = 2 * np.einsum("ijkl,kl->ij", eri, dm)
    b = -np.einsum("iklj,kl->ij", eri, dm)
    close(x, (a + b)[v, i].T)
    close(y, (a + b)[i, v])
    c = data["active"]
    close(h, c @ a[v, v] @ c.T)
    close(exchange, c @ b[v, v] @ c.T)
    assert np.linalg.norm(exchange - exchange.T) > 1e-3
    close(light.contract(data, z, -m)[3], exchange.T)


@pytest.mark.parametrize("w", [0.0, 0.21, -0.21])
def test_two_hands_against_independent_linear_pencil(w):
    rng = np.random.default_rng(77)
    n = 7
    a, b = rng.normal(size=(2, n, n)) * 0.02
    a = a + a.T + np.eye(n)
    b = b + b.T
    f = rng.normal(size=(3, n)) * 0.04
    d = rng.normal(size=n)
    u = np.array([0.0, 1.0, 0.0])
    mass = 1.8
    c = np.eye(3) + 0.25
    eye = w * np.eye(n)
    bath = c - w * w * mass * np.eye(3)
    mat = np.block([[a - eye, b, -f.T], [b, a + eye, -f.T], [-2 * f, -2 * f, bath]])
    ref = np.linalg.solve(mat, -np.r_[d, d, u])
    z, m, p, q = light.solve(a + b, light.inverse(a - b), f, d, u, c, w, 1 / mass)
    close(np.r_[z + m, z - m, p], ref)
    close(bath @ q, -u)
    if w:
        assert np.linalg.norm(m) > 1e-2
    else:
        close(m, 0)
        close(
            z,
            np.linalg.solve(
                a + b - 4 * f.T @ np.linalg.solve(c, f),
                -d - f.T @ np.linalg.solve(c, u),
            ),
        )


def test_static_against_relaxed_finite_field():
    """Reoptimize a closed shell in a field and compare the active derivative."""
    rng = np.random.default_rng(512)
    b = rng.normal(size=(5, 4, 4)) * 0.035
    b += b.swapaxes(1, 2)
    eri = np.einsum("pij,pkl->ijkl", b, b)
    field = rng.normal(size=(3, 4, 4)) * 0.02
    field += field.swapaxes(1, 2)
    bath = np.eye(3) + 0.05
    u = np.array([0.0, 0.0, 1.0])
    mu = rng.normal(size=(4, 4))
    mu += mu.T
    ref = np.diag([1.0, 0.0, 0.0, 0.0])
    eps = np.array([0.0, 1.0, 1.3, 1.7])

    def relax(t):
        dm = ref.copy()
        for _ in range(30):
            change = dm - ref
            p = np.linalg.solve(bath, 2 * np.einsum("pij,ij->p", field, change) - t * u)
            h = np.diag(eps) + t * mu - np.einsum("p,pij->ij", p, field)
            h += 2 * np.einsum("ijkl,kl->ij", eri, change) - np.einsum(
                "iklj,kl->ij", eri, change
            )
            c = np.linalg.eigh(h)[1][:, 0]
            new = np.outer(c, c)
            if np.linalg.norm(dm - new) < 5e-15:
                return h
            dm = new
        raise ArithmeticError("nonstationary finite field")

    v = slice(1, None)
    a = np.diag(eps[1:]) + 3 * eri[0, v, 0, v] - eri[0, 0, v, v]
    z, m, p, q = light.solve(a, np.eye(3), field[:, 0, v], mu[0, v], u, bath, 0.0, 1.0)
    data = dict(oo=b[:, :1, :1], ov=b[:, :1, v], vv=b[:, v, v], active=np.eye(3))
    _, _, h, k = light.contract(data, z[None], m[None])
    calc = mu[v, v] + h + k - np.einsum("p,pij->ij", p, field[:, v, v])
    t = 1.0e-5
    close(calc, (relax(t) - relax(-t))[v, v] / (2 * t), atol=2e-9)
    assert np.linalg.norm(q - p) > 1e-3


def test_forbidden_direction_and_unstable_poles():
    _, labels, gap, _ = factors()
    lines = [light.Sector(labels, gap, k) for k in range(4)]
    bad = np.ones((3, *gap.shape))
    with pytest.raises(ValueError, match="axes"):
        light.axes(lines, bad)
    with pytest.raises(ValueError):
        light.Sector(labels[:-1], gap, 0)
    with pytest.raises(ValueError):
        light.inverse_mass(0)
    with pytest.raises(ArithmeticError, match="unstable"):
        light.inverse(-np.eye(3))
    eye = np.eye(3)
    for f, w in ((eye, 0.0), (eye * 0.01, 1.01)):
        with pytest.raises(ArithmeticError, match="unstable"):
            light.solve(eye, eye, f, eye[0], eye[1], eye, w, 1.0)


def read(key):
    return json.loads((run.HERE / f"ce_light_{key}.json").read_bytes())


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    db = tmp_path_factory.mktemp("light") / "spectra.sqlite"
    ce_absorbance.build(db)
    return db


@pytest.mark.parametrize("key", ["film", "paterek", "film_aug"])
def test_archive_and_remeasure(key, database):
    r = read(key)
    a = r["frame"]
    assert a["key"] == key and r["term_order"] == run.TERMS
    assert a["source"]["radial_splines"] == 132
    assert a["inner"] == "aug-cc-pvtz"
    assert a["exterior"]["basis"] == ("aug-cc-pvdz" if key == "film_aug" else "cc-pvdz")
    assert a["exterior"]["count"] == 32
    assert len(a["frame_sha"]) == 64 and a["bath_error_Ha"] < 1e-10
    for path, digest in {**r["sha256"], **a["source"]["sha256"]}.items():
        assert run.ce_structure.sha(run.ce_outer.ROOT / path) == digest, path
    result = r["prediction"]
    close(result["bands_cm1"], a["bands"]["bands_cm1"][:2], 1e-7)
    close(result["f"]["bare"], a["bands"]["oscillator_strength"][:2], 1e-10)
    assert r["experiment"] == run.score(key, result, database)
    gram = np.array(result["dynamic_gram"])
    close(gram.sum(axis=(1, 2)), result["f"]["dynamic"])
    close(np.sum(result["dynamic_axes"], axis=1), result["f"]["dynamic"])
    assert np.all(np.linalg.eigvalsh(gram) > -1e-12)
    # Non-additive interference, including the sign of the bare/Hartree term.
    assert np.all(gram[:, 0, 2] < 0) and np.all(gram[:, 0, 3] > 0)
    c = r["checks"]
    assert sorted(c["irreps"]) == [1, 2, 3] and c["sizes"] == [4982] * 4
    n = 3 if key == "paterek" else 15
    assert len(c["omega_Ha"]) == n and c["omega_Ha"][0] == 0
    assert len(c["axes"]) == 3 and all(len(axis) == n for axis in c["axes"])
    for axis in c["axes"]:
        assert axis[0]["exchange_skew"] < 1e-10
        for i, q in enumerate(axis):
            assert max(q["residual"]) < 1e-8 and q["polarizability_au"] > 0
            if i:
                assert q["exchange_skew"] > 1e-6 and q["x_norm"] > q["y_norm"] > 0
    if n == 3:
        assert "proxy" not in r["experiment"] and "thermal" not in result
        return
    thermal = result["thermal"]
    pop = np.array(thermal["population"])
    energies = np.array(thermal["initial_cm1"])
    close(pop.sum(), 1.0)
    close(
        np.log(pop[0] / pop),
        energies / HARTREE_CM1 * HARTREE_EV / (295.0 * BOLTZMANN_EV),
    )
    lines = np.array(thermal["lines_cm1"])
    close(lines, np.array(result["bands_cm1"])[None, :] - energies[:, None], 1e-8)
    close(np.array(c["omega_Ha"])[1:] * HARTREE_CM1, lines.ravel(), 1e-8)
    for model, data in thermal["models"].items():
        fs = np.array(data["f"])
        close(fs[0], result["f"][model])
        close(pop @ fs, data["total"])
        close(pop @ (fs * lines) / (pop @ fs), data["centroid_cm1"], 1e-8)
        # Independent window count, using wave number directly.
        strengths = np.sum([pop[i] * f for i, f in enumerate(fs)], axis=0)
        assert data["ratio"] == pytest.approx(strengths[1] / strengths[0])
        weights = pop[:, None] * fs
        windows = [
            weights[(1e7 / hi < lines) & (lines <= 1e7 / lo)].sum()
            for lo, hi in ((400, 550), (300, 400))
        ]
        close(windows, data["windows"])
        assert data["window_ratio"] == pytest.approx(windows[1] / windows[0])


@pytest.mark.parametrize("key", ["film", "paterek", "film_aug"])
def test_signed_spinor_replay_and_thermal_normalization(key):
    pytest.importorskip("pyscf")
    r = read(key)
    diagonal = np.array(r["diagonal"])
    increment = np.array(r["increment"])
    terms = np.array(r["tensors"])
    close(
        run.frequencies(diagonal, increment, key != "paterek"), r["checks"]["omega_Ha"]
    )
    # Polarization and Kramers sums do not depend on the Cartesian axes.
    rotate = np.linalg.qr(np.random.default_rng(716).normal(size=(3, 3)))[0]
    rotated = np.einsum("xy,fkyij->fkxij", rotate, terms)
    for t in (terms, rotated):
        q = run.amplitudes(diagonal, increment, t)
        p = r["prediction"]
        close(q["bands_cm1"], p["bands_cm1"], 1e-8)
        close(q["dynamic_gram"], p["dynamic_gram"], 1e-10)
        for label in q["f"]:
            close(q["f"][label], p["f"][label], 1e-10)
            if key != "paterek":
                cold = p["thermal"]["models"][label]
                hot = q["thermal"]["models"][label]
                close(hot["f"], cold["f"], 1e-10)
                close(hot["window_ratio"], cold["window_ratio"], 1e-8)
    # Finite-frequency transpose reverses the time ordering.
    rev = run.amplitudes(diagonal, increment, terms.swapaxes(-1, -2))
    assert abs(rev["ratio"]["dynamic"] - p["ratio"]["dynamic"]) > 1e-6
    terms[0, 0, 0, 0, 1] += 1.0
    with pytest.raises(ValueError):
        run.amplitudes(diagonal, increment, terms)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="EFG first band outside the one-percent gate",
)
def test_individual_positions():
    assert all(
        max(abs(np.array(read(k)["experiment"]["relative"]))) <= 0.01
        for k in ("film", "paterek")
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Cold vertex alone further suppresses f2/f1",
)
def test_lowest_pair_dynamic_improvement():
    for key in ("film", "film_aug"):
        target = read(key)["experiment"]["proxy"]["chord"]["relative"]
        assert abs(target["dynamic"]) < abs(target["bare"])


def test_independent_pyscf_singlet_response_on_a_molecule():
    """Check the time-order convention and both legs against PySCF DF-RHF."""
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf
    from pyscf.tdscf import rhf

    with lib.with_omp_threads(1):
        mol = gto.M(atom="Li 0 0 0; H .1 -.2 1.57", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run()
        assert mf.converged
        no = mol.nelectron // 2
        c = mf.mo_coeff
        v = c[:, no:]
        o = c[:, :no]
        gap = mf.mo_energy[None, no:] - mf.mo_energy[:no, None]
        b = lib.unpack_tril(np.vstack(list(mf.with_df.loop())))
        data = dict(
            oo=o.T @ b @ o, ov=o.T @ b @ v, vv=v.T @ b @ v, active=np.eye(v.shape[1])
        )
        z, m = np.random.default_rng(134).normal(size=(2, *gap.shape))
        x, y = z + m, z - m
        a, d, h, k = light.contract(data, z, m)
        expected = rhf.gen_tdhf_operation(mf)[0](np.stack([x, y]))
        close(expected[0], np.r_[(a + gap * x).ravel(), -(d + gap * y).ravel()], 1e-10)
        dm = v @ x.T @ o.T + o @ y @ v.T
        j, e = mf.get_jk(dm=dm, hermi=0)
        close(v.T @ (2 * j - e) @ v, h + k, 1.0e-10)
