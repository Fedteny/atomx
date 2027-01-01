"""Check the uncompressed time orders and all 93 occupied directions."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_joint_light as joint
from docs.branch_physics import ce_joint_light_frame as frame
from docs.branch_physics import ce_joint_light_run as run
from docs.branch_physics import ce_light, ce_light_run, ce_samples
from scripts.experimental_sources import ce_absorbance


def close(x, y, tol=1e-11):
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


@pytest.mark.parametrize("seed", [61, 791])
def test_all_shifts_same_as_two_hands(seed):
    """Distinguish the oscillator mass, sign, crossed exchange and time order."""
    rng = np.random.default_rng(seed)
    n, r = 26, 7
    h, k = rng.normal(size=(2, n, n)) * 0.04
    a = h + h.T + np.eye(n) * 2
    b = k + k.T
    f = rng.normal(size=(r, n)) * 0.02
    u = rng.normal(size=r)
    d = rng.normal(size=n)
    bath = np.eye(r) * 1.4 + 0.012
    imass = 0.87
    w = np.array([0.0, 0.26, 0.32, -0.32, 0.11, 0.19, 0.37, 0.11])
    z, m, p, q, check = joint.solve(
        a + b, ce_light.inverse(a - b), f, d, u, bath, w, imass
    )
    assert 1 < check["dimension"] < n + r
    assert max(check["relative"]) < 1.0e-13
    for i, freq in enumerate(w):
        c = bath - np.eye(r) * (freq**2 / imass)
        t = np.eye(n) * freq
        matrix = np.block([[a - t, b, -f.T], [b, a + t, -f.T], [-2 * f, -2 * f, c]])
        exact = np.linalg.solve(matrix, -np.r_[d, d, u])
        close(np.r_[z[i] + m[i], z[i] - m[i], p[i]], exact)
        close(c @ q[i], -u)
    close(z[2], z[3])
    close(m[2], -m[3])
    close(m[0], 0.0)
    close(p[-1], p[4])


def test_reject_unstable_and_unphysical_inputs():
    eye = np.eye(3)
    for f, w in ((eye, np.zeros(2)), (eye * 0.01, np.array([0.0, 1.2]))):
        with pytest.raises(ArithmeticError, match="unstable"):
            joint.solve(eye, eye, f, eye[0], eye[1], eye, w, 1.0)
    for w in (np.ones((3, 1)), np.array([]), np.array([np.nan])):
        with pytest.raises(ValueError):
            joint.solve(eye, eye, eye * 0.01, eye[0], eye[1], eye, w, 1.0)
    with pytest.raises(ValueError, match="empty"):
        joint.solve(
            eye, eye, eye * 0.01, eye[0] * 0, eye[1] * 0, eye, np.array([0.2]), 1.0
        )


def test_joint_full_ao_residual_on_synthetic_irreps():
    """No screen, energy or orbital truncation precedes unprojected checks."""
    n, m = 4, 8
    labels = np.arange(n + m) % 4
    rng = np.random.default_rng(234)
    b = rng.normal(size=(16, n + m, n + m)) * 0.015
    irrep = labels[:, None] ^ labels
    b = (b + b.swapaxes(1, 2)) * (irrep == np.arange(16)[:, None, None] % 4)
    f = rng.normal(size=(3, n + m, n + m)) * 0.012
    f = (f + f.swapaxes(1, 2)) * (irrep == np.arange(1, 4)[:, None, None])
    d = rng.normal(size=(3, n + m, n + m))
    d = (d + d.swapaxes(1, 2)) * (irrep == np.arange(1, 4)[:, None, None])
    # Three independent local symmetry drives, one lab-frame site.
    axes = ce_light.ce_modes._AXES
    lab = (axes.T @ f.reshape(3, -1)).reshape(f.shape)
    active = rng.normal(size=(12, m))
    data = dict(
        gaps=rng.uniform(0.8, 1.0, size=(n, m)),
        labels=labels,
        cell=np.array(22.7),
        oo=b[:, :n, :n],
        ov=b[:, :n, n:],
        vv=b[:, n:, n:],
        active=active,
        fo=lab[:, :n, n:],
        ft=active @ lab[:, n:, n:] @ active.T,
        hessian=np.eye(3),
        bare=active @ d[:, n:, n:] @ active.T,
        dipole=d[:, :n, n:],
    )
    terms, checks = joint.driven(data, np.array([0.0, 0.18, -0.18, 0.13]))
    assert terms.shape == (4, 5, 3, 12, 12)
    assert max(max(q["residual"]) for row in checks["axes"] for q in row) < 1e-10
    close(terms[1], terms[2].swapaxes(-1, -2))
    assert np.linalg.norm(terms[1] - terms[2]) > 1e-4


CASES = ("film", "paterek", "film_aug")


def archived(name):
    return json.loads((frame.HERE / f"ce_joint_light_{name}.json").read_bytes())


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("joint-light") / "spectra.sqlite"
    ce_absorbance.build(path)
    return path


@pytest.mark.parametrize("key", CASES)
def test_match_same_stationary_operators_and_scans(key, database):
    row = archived(key)
    r = row["frame"]
    i = frame.CASES[key]
    old = json.loads((frame.HERE / "ce_mutual.json").read_bytes())["rows"][i]
    assert (
        r["key"] == key and r["index"] == i and row["term_order"] == ce_light_run.TERMS
    )
    assert r["source"]["radial_splines"] == 132
    for k in ("structure", "inner", "outer", "site_sha256", "radial_sha", "aux"):
        assert r[k] == old[k]
    g = r["ground"]
    assert all(
        g[k] == old["ground"][k]
        for k in ("basis_sha256", "geometry_sha256", "nao", "naux")
    )
    assert (
        g["dipoles"] == 152
        and g["free"]["clamped"] == 0
        and g["clamped"]["clamped"] == 40
    )
    assert abs(g["free"]["electrons"] - 186) < 1e-9
    assert g["free"]["retained_gradient_Ha"] < 1e-10
    assert r["bath_error_Ha"] < 1e-9 and max(r["canonical"].values()) < 1e-8
    for path, digest in {**r["source"]["sha256"], **row["sha256"]}.items():
        assert frame.ce_structure.sha(frame.ce_outer.ROOT / path) == digest, path
    p = row["prediction"]
    bare = old["variants"]["free"]["bands"]
    close(p["bands_cm1"], bare["bands_cm1"][:2], 1e-7)
    close(p["f"]["bare"], bare["oscillator_strength"][:2], 1e-10)
    trial = ce_light_run.score(r["structure"]["geometry"], p, database)
    assert trial == row["experiment"]
    if key == "paterek":
        assert "proxy" not in trial
    else:
        assert trial["scan"] == "yag-gorbenko-2023-fig3-1"
        assert trial["proxy"]["chord"]["area_ratio"] == pytest.approx(0.18339640204153)
    check = row["checks"]
    assert sorted(check["irreps"]) == [1, 2, 3]
    assert sum(check["sizes"]) == 93 * (g["nao"] - 93)
    assert len(check["omega_Ha"]) == 15 and check["omega_Ha"][0] == 0
    assert len(check["axes"]) == len(check["krylov"]) == 3
    for a, v in zip(check["axes"], check["krylov"], strict=True):
        assert len(a) == len(v["relative"]) == 15
        assert max(v["relative"]) < 1.0e-13
        assert a[0]["exchange_skew"] < 1.0e-10
        assert all(q["exchange_skew"] > 1.0e-6 for q in a[1:])
        assert all(
            max(q["residual"]) < 1.0e-8 and q["polarizability_au"] > 0 for q in a
        )
    assert row["peak_KiB"] < 48 * 2**20 and check["estimate_bytes"] < 47 * 2**30
    assert (
        row["wall_s"]
        >= row["response_s"]
        >= sum(check[k] for k in ("gram_s", "solve_s", "check_s"))
    )


@pytest.mark.parametrize("key", CASES)
def test_coherent_tensor_replay_and_temperatures(key):
    pytest.importorskip("pyscf")
    row = archived(key)
    diagonal = np.array(row["diagonal"])
    inc = np.array(row["increment"])
    terms = np.array(row["tensors"])
    close(ce_light_run.frequencies(diagonal, inc, True), row["checks"]["omega_Ha"])
    q = ce_light_run.amplitudes(diagonal, inc, terms)
    q["cold"], contrast = run.cooling(q)
    p = row["prediction"]
    close(q["dynamic_gram"], p["dynamic_gram"])
    close(np.sum(p["dynamic_gram"], axis=(1, 2)), p["f"]["dynamic"])
    assert np.linalg.norm(np.array(p["dynamic_gram"])[:, 0, 2]) > 1e-6
    for name, T in (("cold", 77.0), ("thermal", 295.0)):
        v = p[name]
        assert v["temperature_K"] == T
        close(v["population"], ce_samples.thermal(v, T)["population"])
        close(np.sum(v["population"]), 1.0)
        close(v["population"], q[name]["population"])
        close(v["lines_cm1"], q[name]["lines_cm1"], 1e-7)
        for model, a in v["models"].items():
            close(a["f"], q[name]["models"][model]["f"])
            close(a["f"][0], p["f"][model])
            close(np.asarray(v["population"]) @ np.asarray(a["f"]), a["total"])
            close(a["windows"], q[name]["models"][model]["windows"])
            close(a["window_ratio"], a["windows"][1] / a["windows"][0])
    close(ce_samples.thermal(p["thermal"], 1.0)["ratio"], p["ratio"]["dynamic"])
    close(contrast["cold_over_room"], row["cooling"]["cold_over_room"], 1.0e-8)
    for label in ("room", "cold"):
        for name, data in row["cooling"][label].items():
            close(data, contrast[label][name], 1.0e-8)


@pytest.mark.parametrize(
    "key",
    [
        "film",
        pytest.param(
            "paterek",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="EFG first band misses one percent",
            ),
        ),
        pytest.param(
            "film_aug",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Adding diffuse functions moves both film bands outside one percent",
            ),
        ),
    ],
)
def test_individual_one_percent_gate(key):
    assert np.all(abs(np.asarray(archived(key)["experiment"]["relative"])) <= 0.01)
