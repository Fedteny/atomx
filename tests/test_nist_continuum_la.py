"""Independent lattice, time-reversal and multiplet controls for the La test."""

import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import block_diag
from scipy.special import erfc

from atomx.properties.transitions import la_radial as rad


def test_nacl_ionic_energy_and_self_term():
    # Unit nearest-neighbour distance. Compare the Ewald self removal against
    # a product of 1D alternating Gaussian sums integrated to recover 1/r.
    k = np.arange(1, 501)

    def integrand(t):
        if t < 0.025:
            return -1.0
        s = 1 + 2 * ((-1.0) ** k @ np.exp(-((t * k) ** 2)))
        return s**3 - 1

    direct = 2 / np.sqrt(np.pi) * quad(integrand, 0, 9, epsabs=1e-13, epsrel=1e-13)[0]
    assert direct == pytest.approx(-1.747564594633, abs=1e-12)
    coords = np.indices((2, 2, 2)).reshape(3, -1).T
    charges = (-1.0) ** coords.sum(axis=1)
    for eta in (1.0, 1.6):
        field = rad.ewald([2, 2, 2], coords, charges, [[0, 0, 0]], eta, 8, 6)
        assert field.at([[0.0, 0.0, 0.0]])[0] == pytest.approx(direct, abs=1e-12)
        with pytest.raises(ValueError, match="singularity"):
            field.at([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="neutral"):
        rad.ewald([2, 2, 2], coords, charges + 1, [[0.0, 0.0, 0.0]], 1.0, 8, 6)
    with pytest.raises(ValueError, match="missing"):
        rad.ewald([2, 2, 2], coords, charges, [[0.0, 0.0, 0.0]] * 2, 1.0, 8, 6)


def toy():
    rng = np.random.default_rng(2901)
    weak = np.diag(np.repeat(np.tile([1.0, -1.0], 3), 7))
    x = rng.normal(size=(42, 42)) * 0.01
    block = 6 * np.eye(42) - weak + x + x.T
    gas = np.array([block, block + 0.7 * np.eye(42)])
    levels = np.linspace(3, 3.5, 84)
    gauge = rad.real_frame(np.eye(84))
    rot, _ = np.linalg.qr(rng.normal(size=(84, 84)))
    return gas, gauge.conj().T @ rot, levels


def test_ground_limit_and_full_complement():
    gas, rotation, levels = toy()
    h, idx, c, detail = rad.embed(
        gas, gas, np.zeros((42, 42)), rotation, levels, np.eye(42)
    )
    assert detail["gas_residual_eV"] < 1e-11
    np.testing.assert_array_equal(idx, np.arange(168))
    np.testing.assert_allclose(c.conj().T @ c, np.eye(84), atol=1e-12)
    np.testing.assert_allclose(h @ c, c * levels, atol=1e-12)
    expected = np.sort(
        np.concatenate(
            [
                levels,
                np.linalg.eigvalsh(gas[0])[21:],
                *([np.linalg.eigvalsh(gas[1])[21:]] * 3),
            ]
        )
    )
    np.testing.assert_allclose(np.linalg.eigvalsh(h), expected, atol=1e-12)
    with pytest.raises(ValueError, match="incomplete"):
        rad.radial_shell(np.eye(42))
    with pytest.raises(ValueError, match="time reversal"):
        rad.embed(gas, gas, np.zeros((42, 42)), np.eye(84), levels, np.eye(42))


@pytest.mark.parametrize("active", [False, True])
def test_signed_radial_rotation_keeps_transfer_and_spin(active):
    gas, rotation, levels = toy()
    rng = np.random.default_rng(4101)
    x = rng.normal(size=(2, 47, 47)) * 0.07
    mol = x + x.swapaxes(1, 2) + np.eye(47) * 6
    metric = (
        np.eye(42) * 0.9
        + np.diag(np.full(41, 0.03), 1)
        + np.diag(np.full(41, 0.03), -1)
    )
    static = np.diag(-np.linspace(0.05, 0.7, 42))
    h, i, c, report = rad.embed(
        mol, gas, static, rotation, levels, metric, active=active
    )
    assert min(report["active_weights"]) > 0.5
    assert np.linalg.norm(h[i][:, 42:47]) > 0.1
    # Rotate the whole second radial sector. The first shell is unchanged.
    transform = np.kron(np.eye(3), np.diag([1.0] * 7 + [-1.0] * 7))
    full = block_diag(transform, np.eye(5))
    h2, j, d, _ = rad.embed(
        full @ mol @ full.T,
        transform @ gas @ transform.T,
        transform @ static @ transform.T,
        rotation,
        levels,
        transform @ metric @ transform.T,
        active=active,
    )
    total = np.kron(np.eye(4), full)
    np.testing.assert_allclose(total @ h @ total.T, h2, atol=1e-11)
    np.testing.assert_allclose(total[np.ix_(j, i)] @ c, d, atol=1e-11)
    with pytest.raises(ValueError, match="active shell"):
        rad.embed(
            mol, gas, static, rotation, levels, np.zeros_like(metric), active=active
        )


@pytest.fixture(scope="module")
def la():
    pytest.importorskip("pyscf")
    from docs.nist_continuum import la

    return la


@pytest.fixture(scope="module")
def data(la):
    return json.loads((la.HERE / "la.json").read_bytes())


def test_s_gaussian_ao_against_screened_point_potential(la):
    # Product of equal-exponent s Gaussians is itself spherical at the midpoint.
    mol = la.gto.M(
        atom="He 0 0 0; He 0 0 1; He 1 2 -1",
        basis={"He": [[0, [0.7, 1]]]},
        verbose=0,
        unit="Bohr",
    )
    s = mol.intor_symmetric("int1e_ovlp")
    for split in (la.MAIN, la.CHECK):
        field = la.field("lco", split)
        v = field.potential_matrix(mol)
        for i, j in np.ndindex((3, 3)):
            x = mol.atom_coords()[[i, j]].mean(axis=0)
            r = np.linalg.norm(field.points[~field.omit] - x, axis=1)
            finite = field.charges[~field.omit] @ (erfc(np.sqrt(1.4) * r) / r)
            expected = (field.at(x[None])[0] - finite) * s[i, j]
            assert v[i, j] == pytest.approx(expected, abs=1e-10)


def test_fragment_subtraction_and_point_symmetry(la):
    probes = np.array([[1.0, 2.0, -2.0], [3.0, 0.4, 1.3], [-1.0, 0.0, 3.0]])
    for tag in la.old.LATTICE:
        p = la.field(tag, la.MAIN)
        assert sorted(p.charges[p.omit]) == [-2.0] * 9 + [3.0]
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(p.at(probes), p.at(probes @ rot), atol=1e-10, rtol=0)
        # Removing another source subtracts its full bare 1/r, even though
        # it is represented in two parts.
        index = np.flatnonzero(~p.omit)[0]
        flags = p.omit.copy()
        flags[index] = True
        alt = rad.Ewald(p.points, p.charges, flags, p.reciprocal, p.coefficients, p.eta)
        bare = p.charges[index] / np.linalg.norm(p.points[index] - probes, axis=1)
        np.testing.assert_allclose(
            p.at(probes) - alt.at(probes), bare, atol=1e-11, rtol=0
        )


def lattice_energy(la, tag):
    """Two independent neutral periodic sums per formal La2CuO4 in eV."""
    a, c = la.old.LATTICE[tag]
    lengths = np.array([a, a, c]) / la.prior.AO
    z, ap = la.old.Z_LA, la.old.Z_O
    # Independent motif centered on Cu. No external ions or reduced charges.
    motif = np.array(
        [
            [0, 0, 0],
            [0, 0.5, 0],
            [0.5, 0, 0],
            [0, 0, ap],
            [0, 0, -ap],
            [0, 0, z],
            [0, 0, -z],
        ]
    )
    sites = np.vstack([motif, motif + 0.5]) * lengths
    q = np.tile([2, -2, -2, -2, -2, 3, 3], 2)
    offsets = sites[None, :, :] - sites[:, None, :]
    # Cartesian Gaussian product factorization of 1/r. The t -> 0 term
    # vanishes exponentially by neutrality, leaving only the self subtraction.
    steps = np.arange(-50, 51)
    distances = (offsets[:, :, :, None] + lengths[:, None] * steps) ** 2

    def integrand(t):
        if t < 0.018:
            return float(-q @ q)
        pair = np.exp(-t * t * distances).sum(axis=-1).prod(axis=-1)
        return q @ pair @ q - q @ q

    energy = (
        quad(integrand, 0, 6, epsabs=1e-10, epsrel=1e-10)[0]
        * la.EV
        / (2 * np.sqrt(np.pi))
    )
    # Evaluate the four distinct sites in the Ewald lattice (fragment replaced).
    values = []
    for split in [la.MAIN, la.CHECK]:
        field = la.field(tag, split)
        v = []
        for target in [[0, 0, 0], [0, 0, -z], [0.5, 0, 0.5 - z], [0, 0, ap - z]]:
            point = np.asarray(target) * lengths
            mask = np.linalg.norm(field.points - point, axis=1) < 1e-10
            assert mask.sum() == 1
            omit = rad.Ewald(
                field.points,
                field.charges,
                mask,
                field.reciprocal,
                field.coefficients,
                field.eta,
            )
            v.append(omit.at(point[None])[0])
        values.append(np.dot([6, 2, -4, -4], v) * la.EV / 2)
    return energy, values


def test_neutral_lattice_energy(la):
    for tag in la.old.LATTICE:
        independent, values = lattice_energy(la, tag)
        np.testing.assert_allclose(values, independent, rtol=0, atol=1e-6)


def test_identity_keeps_ao_order_but_not_dictionary_insertion_order(la):
    from types import SimpleNamespace

    from pyscf import df

    mol = la.molecule("lco", "main")
    aux = df.addons.make_auxmol(mol, la.prior.AUX)
    f = SimpleNamespace(mol=mol, with_df=SimpleNamespace(auxmol=aux))
    ref = json.loads(la.PREVIOUS.read_bytes())["films"]["lco"]["fragments"]["main"][
        "ground"
    ]
    assert la.fingerprint(f) == ref["atomic_input_sha256"]
    aux._basis = dict(reversed(list(aux._basis.items())))
    assert la.fingerprint(f) == ref["atomic_input_sha256"]
    aux._basis["La"] = aux._basis["La"][::-1]
    assert la.fingerprint(f) != ref["atomic_input_sha256"]


def test_baseline_and_projection_controls(la, data):
    assert data["source_sha256"] == la.sources()
    assert data["NIST_sha256"] == la.old.base.TSV_SHA
    assert data["atom"]["free_replay_error"] < 1e-8
    assert data["atom"]["drift_eV"] < 1e-8
    before = json.loads(la.PREVIOUS.read_bytes())
    assert data["atom"]["score"]["mae_eV"] == pytest.approx(
        before["atom"]["score"]["mae_eV"], abs=1e-10
    )
    for k, v in data["atom"]["score"]["intervals"].items():
        assert v["theory_eV"] == pytest.approx(
            before["atom"]["score"]["intervals"][k]["theory_eV"], abs=1e-10
        )
    for film in data["films"].values():
        for method, record in film["fragments"].items():
            ground = record["ground"]
            assert ground["gradient_Ha"] < 1e-5 and ground["gap_Ha"] > 0
            assert ground["occupied"] == 49
            if method != "border":
                assert max(ground["ao_diff_eV"], ground["nuclear_diff_eV"]) < 0.001
            for n, p in record["subspaces"].items():
                assert len(p["f_weights"]) == 7 * int(n)
                assert min(p["f_weights"]) > 1e-10
                assert p["occupied_weight"] > 0.5
                assert p["gap_eV"] > 0
                assert max(p["screening_range_eV"]) <= 1e-9
                assert p["screening_residual"] < 1e-9


def test_full_four_film_replay(la, data):
    for tag, (meta, x, y) in la.old.rixs.films(la.old.rixs.records()).items():
        row = data["films"][tag]
        assert all(meta[k] == row[k] for k in ("id", "sha256", "data_sha256"))
        models = row["models"]
        assert (
            max(
                models["border1"][k]
                for k in ("same_matrix_eV", "same_matrix_profile_relative")
            )
            < 1e-6
        )
        assert (
            len([k for k in models if k.startswith(("border", "periodic", "small"))])
            == 10
        )
        for k, item in models.items():
            if k in ("TDA", "screened", "hole", "atom"):
                continue
            n = int(k.split("_")[0][-1])
            assert item["n"] == 1344 * n
            assert item["residual_eV"] < 1e-8 and item["gas_residual_eV"] < 1e-8
            assert min(item["gas_shell_weights"]) > 0.5
            assert 0 < item["window_fraction"] < 1
            assert 0 <= item["in_window_d1_weight"] <= 1
            assert item.get("quad_relative", 0) < 1e-7
            p = np.array(item["normalized_profile"])
            assert len(p) == 214 and min(p) >= 0
            assert la.old.rixs.trapezoid(p, x) == pytest.approx(1)
            assert la.old.compare(x, y, p) == pytest.approx(item["absolute"], abs=1e-11)
            assert x[p.argmax()] == item["maximum_eV"]
            assert item["d1_error_eV"] == pytest.approx(
                item["d1_eV"] - la.old.rixs.FILMS[tag][1]
            )
    assert data["summary"] == la.summary(data["films"])
    with pytest.raises(ValueError):
        la.summary({"lco": data["films"]["lco"]})


def test_radial_effect_is_not_a_window_alignment(data):
    for f in data["films"].values():
        m = f["models"]
        single, main, active, bare = (
            m[k]
            for k in (
                "periodic1",
                "periodic3",
                "periodic3_active",
                "periodic3_unscreened",
            )
        )
        assert (
            single["window_fraction"]
            < main["window_fraction"]
            < active["window_fraction"]
        )
        assert main["d1_eV"] < bare["d1_eV"] < single["d1_eV"] < active["d1_eV"]
        assert bare["absolute"]["r"] > 0.95 and bare["window_fraction"] < 0.30
        assert m["periodic3_active"]["absolute"]["r"] < single["absolute"]["r"]
        assert min(active["active_weights"]) > 0.5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Diffuse 4f overlaps the occupied oxygen space",
)
def test_complete_radial_identity(data):
    for f in data["films"].values():
        p = f["fragments"]["periodic"]["subspaces"]["3"]
        assert min(p["f_weights"]) > 0.5


@pytest.mark.parametrize("model", ["periodic3", "periodic3_active"])
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="D1 remains below all reported energies"
)
def test_first_moment_in_absolute_bounds(data, model):
    assert data["summary"][model]["all_within"]


@pytest.mark.parametrize("model", ["periodic3", "periodic3_active"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Radial and oxygen basis changes exceed frozen tolerances",
)
def test_numerical_convergence(data, model):
    assert data["summary"][model]["numerical_pass"]


@pytest.mark.parametrize("model", ["periodic3", "periodic3_active"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="No joint improvement on the four raw windows",
)
def test_improves_previous_hole_frame(data, model):
    assert all(data["summary"][model]["against"]["hole"].values())


def test_repeat_and_same_matrix_error_are_different(data):
    for row in data["films"].values():
        new = row["models"]["border1"]
        old = row["models"]["hole"]
        assert new["d1_replay_eV"] == pytest.approx(abs(new["d1_eV"] - old["d1_eV"]))
        assert new["d1_replay_eV"] < 1e-6
        relative = np.max(
            abs(np.subtract(new["normalized_profile"], old["normalized_profile"]))
        ) / max(old["normalized_profile"])
        assert new["profile_replay_relative"] == pytest.approx(relative, abs=1e-14)
        assert new["archive_ok"] == (relative <= 1e-6)
        assert new["same_matrix_profile_relative"] < 1e-10


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Independent SCF restart does not reproduce the archived single radial profile to 1e-6",
)
def test_old_single_radial_profile_replay(data):
    assert all(v["models"]["border1"]["archive_ok"] for v in data["films"].values())
