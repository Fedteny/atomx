"""Independent unit, source and observable gates for the La–O fragment."""

import json

import numpy as np
import pytest
from scipy.linalg import block_diag

from atomx.properties.transitions import la_ligands as lig


def test_singlet_triplet_tda_against_explicit_eri():
    rng = np.random.default_rng(20261231)
    f = rng.normal(size=(5, 5))
    f += f.T
    b = rng.normal(size=(7, 5, 5))
    b += b.swapaxes(1, 2)
    eri = np.einsum("mij,mkl->ijkl", b, b)
    singlet, triplet = lig.tda_blocks(
        f[:2, :2], f[2:, 2:], b[:, :2, :2], b[:, 2:, 2:], b[:, :2, 2:]
    )
    for i, a, j, d in np.ndindex(2, 3, 2, 3):
        direct = (
            (i == j) * f[a + 2, d + 2] - (a == d) * f[i, j] - eri[i, j, a + 2, d + 2]
        )
        assert triplet[3 * i + a, 3 * j + d] == pytest.approx(direct)
        assert singlet[3 * i + a, 3 * j + d] == pytest.approx(
            direct + 2 * eri[i, a + 2, j, d + 2]
        )
    with pytest.raises(ValueError):
        lig.tda_blocks(f[:2, :2], f[2:, 2:], b[:, :2, :2], b[:, 2:, 2:], b[:, :2, 3:])


def test_reaction_explicit_particle_hole_inverse_and_gauge():
    rng = np.random.default_rng(55)
    o = rng.normal(size=(5, 2, 2))
    p = rng.normal(size=(5, 3, 3))
    o += o.swapaxes(1, 2)
    p += p.swapaxes(1, 2)
    gaps = rng.uniform(0.1, 2, size=(3, 4))
    b = rng.normal(size=(5, 3, 4))
    ip, rpa, residual = lig.reaction(o, p, b, gaps)
    assert residual < 1e-12
    v = b.reshape(5, -1)
    charge = np.array(
        [
            np.kron(np.eye(2), z) - np.kron(y, np.eye(3))
            for y, z in zip(o, p, strict=True)
        ]
    )
    vertex = np.einsum("ap,aij->pij", v, charge)
    for alpha, calc in ((0, ip), (4, rpa)):
        kernel = np.diag(gaps.ravel()) + alpha * v.T @ v
        direct = -2 * np.einsum("pij,pq,qjk->ik", vertex, np.linalg.inv(kernel), vertex)
        np.testing.assert_allclose(calc, direct, atol=1e-11)
    x = rng.normal(size=(5, 1, 1))
    first, second, _ = lig.reaction(o + x * np.eye(2), p + x * np.eye(3), b, gaps)
    np.testing.assert_allclose([first, second], [ip, rpa], atol=1e-11)
    with pytest.raises(ValueError):
        lig.reaction(o, p, b, -gaps)


def test_rotated_transfer_space_and_complex_resolvent():
    rng = np.random.default_rng(32)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    v, _ = np.linalg.qr(a)
    free = np.zeros((2, 2, 2))
    mol = rng.normal(size=(2, 4, 4))
    mol += mol.swapaxes(1, 2)
    h = lig.transfer_blocks(mol, free, v, np.zeros((2, 2)))
    direct = block_diag(mol[0], *([mol[1]] * 3))
    idx = np.arange(16).reshape(4, 2, 2).transpose(1, 0, 2).ravel()
    t = block_diag(v, np.eye(8))
    np.testing.assert_allclose(h, t.conj().T @ direct[idx][:, idx] @ t, atol=1e-12)
    with pytest.raises(ValueError):
        lig.transfer_blocks(mol, free, a, np.zeros((2, 2)))
    e, u = np.linalg.eigh(h)
    x = np.linspace(-1, 1, 21)
    # Only one coherent amplitude, so the relative phase matters.
    b = np.zeros((16, 1), complex)
    b[0], b[3] = 1, 1j
    narrow = u[:2].conj().T
    amp = u.conj().T @ b
    width = np.array([0.1] * 2 + [0.2] * 14)
    expected = [
        -np.vdot(b, np.linalg.solve(np.diag(z + 1j * width) - h, b)).imag / np.pi
        for z in x
    ]
    actual = lig.response(x, e, narrow, amp, (0.1, 0.2))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    b[3] *= -1
    assert not np.allclose(
        actual, lig.response(x, e, narrow, u.conj().T @ b, (0.1, 0.2))
    )
    with pytest.raises(ValueError):
        lig.response(x, e, narrow, amp, (0.0, 0.2))
    with pytest.raises(ValueError):
        lig.isometry(np.zeros((3, 2)))


@pytest.fixture(scope="module")
def la():
    pytest.importorskip("pyscf")
    from docs.nist_mixed import la

    return la


@pytest.fixture(scope="module")
def data(la):
    return json.loads(la.Path(la.__file__).with_suffix(".json").read_bytes())


def test_boundary_charge_and_c4(la):
    for tag in la.old.LATTICE:
        oxygen, coords, q = la.geometry(tag)
        assert oxygen.shape == (9, 3)
        assert len(q) == 22
        assert sum(q) == pytest.approx(15)
        for (x, y, z), charge in zip(coords, q, strict=True):
            mask = np.linalg.norm(coords - [-y, x, z], axis=1) < 1e-9
            assert mask.sum() == 1 and q[mask][0] == charge


def test_complex_spin_recoupling_against_signed_9j(la):
    old = la.old

    def basis(ks):
        spins = [
            (i, k, m)
            for i, k in enumerate(ks)
            for m in range(1 - 2 * abs(k), 2 * abs(k), 2)
        ]
        return spins, np.ones((2, 2, 1))

    p, h = basis((3, -4)), basis((1, -2))
    u = np.zeros((14, 6, 84))
    col = 0
    expected = []
    for j in range(1, 6):
        jj, _, ls, _, v = old.base.angular(j)
        singlet = v[[spin == 0 for _, spin in ls]]
        expected.append(np.kron(singlet.T @ singlet, np.eye(2 * j + 1)))
        for jp, jh in jj:
            for m in range(-j, j + 1):
                for a, (_, k, mp) in enumerate(p[0]):
                    for b, (_, l, mh) in enumerate(h[0]):
                        if (
                            2 * abs(k) - 1 == jp
                            and 2 * abs(l) - 1 == jh
                            and mp - mh == 2 * m
                        ):
                            u[a, b, col] = old.rixs.tensor(k, l, j, m, mp)
                col += 1
    rotation, weights = la.recouple((None, np.ones(1), u, p, h))
    np.testing.assert_allclose(weights, 1, atol=1e-12)
    proj = rotation[:21].conj().T @ rotation[:21]
    np.testing.assert_allclose(proj, block_diag(*expected), atol=1e-12)


def test_gas_metadata_and_stationary_projections(data, la):
    assert data["source_sha256"] == la.sources()
    assert data["NIST_sha256"] == la.old.base.TSV_SHA
    gas = data["atom"]
    history = json.loads(la.old.HISTORY.read_bytes())
    table = {
        k: history["NIST_cm1"][la.old.base.label(k)]
        for k in la.old.KEYS
        if la.old.base.label(k) in history["NIST_cm1"]
    }
    assert (
        la.old.base.score(
            {k: gas["levels"][la.old.base.label(k)] for k in la.old.KEYS}, table
        )
        == gas["score"]
    )
    assert gas["projection_range"][0] > 0.9
    assert gas["drift_eV"] < 1e-8
    for film in data["films"].values():
        assert film["fragments"].keys() == la.BASIS.keys()
        for name, m in film["fragments"].items():
            for key, n in [("gas_ground", 4), ("ground", 49)]:
                state = m[key]
                assert state["gradient_Ha"] < 1e-5 and state["gap_Ha"] > 0
                assert state["occupied"] == n
            for basis in m["projections"].values():
                p = basis["fragment"]
                assert min(p["occupied_projection"] + p["virtual_projection"]) > 0.5
                assert p["ligand_gap_eV"] > 0 > max(p["screening_range_eV"])
                assert p["screening_residual"] < 1e-9
                lo, hi = p["oxygen_p_edges"]
                assert (lo < 0.5 < hi) == ("oxygen_2p_hopping_eV" in p)
                if name == "main":
                    assert len(p["oxygen_2p_hopping_eV"]) == 3
                    assert (
                        0
                        < np.linalg.norm(p["oxygen_2p_hopping_eV"])
                        < p["p_hopping_norm_eV"]
                    )


def test_experimental_window_and_interference(data, la):
    prior = json.loads(la.PRIOR.read_bytes())["results"]["100"]["films"]
    for tag, (meta, x, y) in la.old.rixs.films(la.old.rixs.records()).items():
        film = data["films"][tag]
        assert all(film[k] == meta[k] for k in ("id", "sha256", "data_sha256"))
        models = film["models"]
        assert models["atom"]["absolute"] == pytest.approx(
            prior[tag]["atom"]["absolute"], abs=1e-9
        )
        assert models["local"]["d1_eV"] == pytest.approx(
            models["transfer"]["d1_eV"], abs=1e-10
        )
        for key in ("local", "transfer", "uncoupled", "screened", "hole"):
            obj = models[key]
            assert obj["n"] == (84 if key == "local" else 1344)
            assert obj["residual_eV"] < 1e-8
            assert obj["local_c4_leak_eV"] < 1e-4
            assert obj["direct_error"] < 1e-8
            assert obj["quad_max_relative"] < 1e-7
            assert obj["d2_phase_flip_before_gaussian"]["unpolarized"] < 1e-9
            assert obj["d2_phase_flip_before_gaussian"]["axial"] > 1e-5
            profile = np.array(obj["normalized_profile"])
            assert profile.shape == (214,) and profile.min() >= 0
            assert la.old.rixs.trapezoid(profile, x) == pytest.approx(1)
            assert la.old.compare(x, y, profile) == pytest.approx(
                obj["absolute"], abs=1e-10
            )
            _, peak, uncertainty = la.old.rixs.FILMS[tag]
            assert obj["d1_error_eV"] == pytest.approx(obj["d1_eV"] - peak)
            assert obj["within"] == (abs(obj["d1_error_eV"]) <= uncertainty)
    assert la.summary(data["films"]) == data["summary"]
    with pytest.raises(ValueError):
        la.summary({"lco": data["films"]["lco"]})


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="La basis reduction loses the resolved 27th ligand O valence p direction",
)
def test_oxygen_identity_survives_basis_change(data):
    for film in data["films"].values():
        for fragment in film["fragments"].values():
            assert (
                "oxygen_2p_hopping_eV" in fragment["projections"]["ground"]["fragment"]
            )


@pytest.mark.parametrize("name", ["screened", "hole"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Local 4f projection and transfer threshold are basis sensitive",
)
def test_basis_10_mev(data, name):
    assert data["summary"][name]["basis_ok"]


@pytest.mark.parametrize("name", ["screened", "hole"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="D1 centroid falls below every measured first component",
)
def test_absolute_position(data, name):
    assert data["summary"][name]["all_within"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Ca and Sr reversed with the ground-state 4f locator",
)
def test_doped_order(data):
    assert data["summary"]["screened"]["doped_order"]


@pytest.mark.parametrize("name", ["screened", "hole"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Neither 4f locator improves both line position and full-window shape over TDA",
)
def test_against_tda(data, name):
    assert all(data["summary"][name]["against"]["TDA"].values())


def test_live_lanthanum_orbitals_and_gas_subtraction(la):
    with la.lib.with_omp_threads(1):
        atom, info = la.solve("", "small_La")
        assert atom.mol.atom_nelec_core(0) == 46
        assert info["occupied"] == 4
        frame = la.atomic_frame(atom)
        with_hole = la.atomic_frame(atom, True)
        np.testing.assert_allclose(frame @ frame.T, with_hole @ with_hole.T, atol=1e-10)
        h, proj, term = la.fragment(atom, frame)
        assert term is None
        np.testing.assert_allclose(proj["occupied_projection"], 1, atol=1e-10)
        np.testing.assert_allclose(proj["virtual_projection"], 1, atol=1e-10)
        diff = lig.transfer_blocks(h, h, np.eye(84), np.zeros((21, 21)))
        np.testing.assert_allclose(diff, np.zeros((84, 84)), atol=1e-12)


def test_cache_rejects_input_and_matrix_drift(la, tmp_path):
    m = dict(
        method=la.stage_identity(),
        tag="lco",
        variant="main",
        matrix_sha256={"test": la.digest(np.eye(2).tobytes())},
    )
    path = tmp_path / "lco_main.npz"
    np.savez(path, metadata=json.dumps(m), test=np.eye(2))
    _, data = la.load_fragment(tmp_path, "lco", "main")
    np.testing.assert_array_equal(data["test"], np.eye(2))
    np.savez(path, metadata=json.dumps(m), test=np.eye(2) * 2)
    with pytest.raises(ValueError, match="different matrix"):
        la.load_fragment(tmp_path, "lco", "main")
    m["tag"] = "lsco"
    np.savez(path, metadata=json.dumps(m), test=np.eye(2))
    with pytest.raises(ValueError, match="different calculation"):
        la.load_fragment(tmp_path, "lco", "main")
