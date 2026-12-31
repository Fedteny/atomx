"""Joint neutral response and explicit A-site substitution on La RIXS."""

import json

import numpy as np
import pytest

from atomx.properties.transitions.la_ligands import reaction
from atomx.properties.transitions.la_relaxation import dispersive_reaction


def test_complete_direct_rpa_poles():
    # Diagonalize the full ligand oscillator matrix directly. This calculation
    # never calls a frequency integral or any compressed orbital contractions.
    rng = np.random.default_rng(17043)
    n, m, p = 2, 3, 7

    def symmetric(shape):
        a = rng.normal(size=shape)
        return (a + a.swapaxes(-1, -2)) / 2

    h, f = symmetric((p, n, n)), symmetric((p, m, m))
    b = rng.normal(size=(p, 3, 4)) / 8
    gap = rng.uniform(0.25, 3, b.shape[1:])
    l = 4 * m * n
    local = symmetric((l, l)) / 5
    expected = np.zeros((l, l))
    q = np.array(
        [
            np.kron(np.eye(4), np.kron(np.eye(n), fa) - np.kron(ha, np.eye(m)))
            for ha, fa in zip(h, f, strict=True)
        ]
    )
    j = b.reshape(p, -1) * np.sqrt(gap.ravel())
    w, c = np.linalg.eigh(np.diag(gap.ravel() ** 2) + 4 * j.T @ j)
    for omega, column in zip(np.sqrt(w), (j @ c).T, strict=True):
        v = np.einsum("p,pij->ij", column, q)
        mat = local + np.eye(l) * (omega - np.linalg.eigvalsh(local)[0])
        expected -= 2 * v @ np.linalg.solve(mat, v) / omega
    full, frozen = dispersive_reaction(h, f, b, gap, local, nodes=64)
    np.testing.assert_allclose(full, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        frozen, np.kron(np.eye(4), reaction(h, f, b, gap)[1]), rtol=0, atol=1e-11
    )
    assert np.linalg.eigvalsh(full - frozen).min() > -1e-10
    assert np.linalg.eigvalsh(full).max() < 0
    shift = rng.normal(size=(p, 1, 1))
    gauge, _ = dispersive_reaction(
        h + shift * np.eye(n),
        f + shift * np.eye(m),
        b,
        gap,
        local + 3 * np.eye(l),
        nodes=64,
    )
    np.testing.assert_allclose(gauge, full, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        dispersive_reaction(h, f, b, -gap, local)


def test_neutral_monopole_and_reference_degeneracy():
    # Identical hole and particle charge operators cancel, including in a
    # degenerate reference manifold. A diagonal-only approximation fails the
    # full Casida test above, independent hole and particle shifts fail here.
    a = np.eye(2)[None, :, :]
    b = np.array([[[1.0, -0.5]]])
    d = np.array([[1.0, 2.0]])
    zero, instant = dispersive_reaction(a, a, b, d, 2 * np.eye(4))
    np.testing.assert_allclose(zero, 0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(instant, zero, rtol=0, atol=1e-14)
    full, instant = dispersive_reaction(a, 2 * a, b, d, np.eye(4))
    np.testing.assert_allclose(full, instant, rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        dispersive_reaction(a, 2 * a, b, d, np.ones((2, 3)))
    with pytest.raises(ValueError):
        dispersive_reaction(a.astype(complex), a, b, d, np.eye(4))


def test_substitution_grid_matches_existing_pbe():
    pytest.importorskip("pyscf")
    from docs.nist_poles import doped

    cell = doped.gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 0.74"
    cell.a = np.eye(3) * 3
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pbe"
    cell.mesh = np.array([18, 16, 16])
    cell.verbose = 0
    cell.build()
    k = cell.make_kpts([1, 2, 1])
    d = np.array([[[1.0, -0.1], [-0.1, 0.9]], [[1.0, 0.12], [0.12, 1.0]]])
    tiled, n = doped.tiled_grid(cell, k)(d)
    full, m = doped.la.periodic_grid(cell, k)(d)
    np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-10)
    assert n == pytest.approx(m, abs=1e-10)


@pytest.fixture(scope="module")
def run():
    pytest.importorskip("pyscf")
    from docs.nist_poles import film, la

    data = film.load()
    assert data["sources"] == la.sources()
    assert data["summary"] == la.summary(data["films"])
    assert set(data["films"]) == set(la.la.old.LATTICE)
    return la, data


def test_electronic_inputs_and_local_states(run):
    la, data = run
    ref = json.loads((la.la.HERE / "la.json").read_bytes())
    assert ref["NIST_sha256"] == data["gas"]["NIST_sha256"]
    for tag, film in data["films"].items():
        info = film["local"]
        assert info["sources"] == la.la_local.sources()
        assert info["quadrature_error_eV"] < 1e-4
        assert info["reaction_range_eV"][1] < 0
        assert info["change_range_eV"][0] > 0
        assert info["ground"]["gradient_Ha"] < 1e-5
        assert info["charge_states"] == 252
        assert info["ligand_pairs"] == 45 * (351 - 49 - 21)
        old = ref["films"][tag]["fragments"]["main"]
        assert info["atomic_input_sha256"] == old["ground"]["atomic_input_sha256"]
        assert info["archived_bytes_match"] == (
            info["fragment_sha256"] == old["fields"]["3"]["matrix_sha256"]
        )
        if "gauge" in film:
            assert max(film["gauge"]["after"].values()) < 1e-8
        if tag == "lco":
            assert "scf" not in film
            continue
        scf = film["scf"]
        cell = la.doped.cell(tag)
        assert cell.natm == 42 and cell.nelectron == 341
        assert scf["dopant"] == cell.atom_symbol(0)
        assert scf["source_sha256"] == la.prev.digest(la.doped.SOURCE.read_bytes())
        energies = np.array(scf["bands"])
        occ, mu = la.doped.occupations(energies, 341)
        np.testing.assert_allclose(occ, scf["occupations"], rtol=0, atol=1e-11)
        assert mu == pytest.approx(scf["mu_Ha"], abs=1e-12)
        assert scf["residual_Ha"] < 1e-5
        assert abs(scf["integrated_number"] - 341) < 0.01
        assert abs(scf["electrons"] - 341) < 1e-8
        assert abs(occ.sum() / 2 - 341) < 1e-8
        assert min(occ[:, :72].ravel()) >= 2 - 1e-8
        assert film["core_gap_eV"] == pytest.approx(
            (energies[:, 72].min() - energies[:, 71].max()) * la.EV, abs=1e-10
        )
        assert len(film["positions"]) == 11
        oxygen = [i for i in range(cell.natm) if cell.atom_symbol(i) == "O"]
        for site, result in film["positions"].items():
            indices, images, distance, sign = la.map_cage(tag, cell, int(site), oxygen)
            assert distance == pytest.approx(result["distance_A"])
            assert result["orientation"] == sign
            np.testing.assert_array_equal(indices, result["sites"])
            np.testing.assert_array_equal(images, result["images"])
            assert result["la_weight_min"] > 0.5
            assert result["fermi_eV"] == pytest.approx(mu * la.EV - result["la5p_eV"])
            assert max(result["moment_residuals"][:4]) < 1e-9
        blocks = np.array([z["bath_eV"] for z in film["positions"].values()])
        pooled = np.array(film["average"]["bath_eV"])
        for power in range(4):
            exact = np.linalg.matrix_power(blocks, power).mean(axis=0)
            test = np.linalg.matrix_power(pooled, power)
            np.testing.assert_allclose(
                exact[:27, :27], test[:27, :27], rtol=0, atol=1e-8
            )


def test_measured_points_and_incoherent_site_average(run):
    la, data = run
    for tag, raw in la.scan_rows().items():
        film = data["films"][tag]
        meta, x, y = raw
        assert all(film[k] == meta[k] for k in ("id", "data_sha256", "sha256"))
        specs = film["spectra"]
        if tag != "lco":
            # Reconstruct actual intensity before window renormalization.
            integrated = np.zeros_like(x)
            strength = 0.0
            for site in film["positions"]:
                row = specs[site]
                strength += row["source_strength"]
                integrated += (
                    row["source_strength"]
                    * row["window_fraction"]
                    * np.array(row["normalized_profile"])
                )
            area = la.la.old.rixs.trapezoid(integrated, x)
            assert specs["joint"]["window_fraction"] == pytest.approx(
                area / strength, abs=1e-12
            )
            np.testing.assert_allclose(
                specs["joint"]["normalized_profile"],
                integrated / area,
                rtol=0,
                atol=1e-12,
            )
        for name, row in specs.items():
            if name != "joint":
                assert row["n"] == 6300 and row["residual_eV"] < 1e-8
            if name != "instant":
                assert abs(row["d1_eV"] - specs["host"]["d1_eV"]) < 1e-8
            curve = np.array(row["normalized_profile"])
            assert len(curve) == 214 and curve.min() >= 0
            assert la.la.old.rixs.trapezoid(curve, x) == pytest.approx(1.0, abs=1e-10)
            assert x[curve.argmax()] == row["maximum_eV"]
            assert la.la.old.compare(x, y, curve) == pytest.approx(
                row["absolute"], abs=1e-10
            )


def test_recomputed_static_spectra(run):
    la, data = run
    ref = la.even.merged(json.loads((la.even.HERE / "even.json").read_bytes())["films"])
    for tag, row in data["films"].items():
        old = ref[tag]["even50"]["spectrum"]
        new = row["spectra"]["instant"]
        rel = np.max(
            np.abs(np.array(new["normalized_profile"]) - old["normalized_profile"])
        ) / max(old["normalized_profile"])
        assert rel == pytest.approx(row["static_relative_max"], abs=1e-15)
        assert rel < 1e-6
        assert abs(old["d1_eV"] - new["d1_eV"]) < 1e-8
        if tag != "lco":
            assert row["oxygen_weight_min"] > 0.5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Rerunning RHF rotates the donor basis in the recorded comparison",
)
def test_previous_fragment_hash(run):
    _, data = run
    assert all(d["local"]["archived_bytes_match"] for d in data["films"].values())


def mirror_differences(la, tag, sites):
    # x -> -x exchanges oxygen sites and flips their p_x functions.
    # The block polar decomposition carries the same transformation to W.
    xyz = la.la.old.cage(*la.la.old.LATTICE[tag])
    mirror = np.diag([-1.0, 1.0, 1.0])
    delta = np.linalg.norm(xyz[:, None] - xyz[None, :, :] @ mirror, axis=-1)
    assert np.max(np.min(delta, axis=1)) < 1e-10
    perm = np.eye(9)[delta.argmin(axis=1)]
    transform = np.kron(np.eye(2), np.kron(perm, mirror))
    for first, second in (
        (7, 35),
        (8, 36),
        (14, 28),
        (15, 29),
        (1, 1),
        (21, 21),
        (22, 22),
    ):
        a, b = (sites[str(i)] for i in (first, second))
        yield (
            abs(a["cage_eV"] - b["cage_eV"]),
            np.max(np.abs(a["bath_eV"] - transform.T @ b["bath_eV"] @ transform)),
        )


def test_reflections_of_removed_oxygen_centroids(run):
    la, data = run
    for tag in la.doped.DOPANTS:
        assert (
            max(
                d
                for d, _ in mirror_differences(la, tag, data["films"][tag]["positions"])
            )
            < 1e-6
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The centroid passes but the full reflected removal operator still fails",
)
def test_reflections_of_bath_operators(run):
    la, data = run
    assert (
        max(
            err
            for tag in la.doped.DOPANTS
            for _, err in mirror_differences(la, tag, data["films"][tag]["positions"])
        )
        < 1e-6
    )


def test_response_with_host_bath(run):
    _, data = run
    for row in data["films"].values():
        new, old = (row["spectra"][name] for name in ("host", "instant"))
        assert abs(new["d1_error_eV"]) < abs(old["d1_error_eV"])
        assert new["absolute"]["r"] > old["absolute"]["r"]
        assert new["absolute"]["R"] < old["absolute"]["R"]
        assert new["window_fraction"] > old["window_fraction"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Joint relaxation leaves a large absolute 3D1 centroid error",
)
def test_absolute_line_within_component_uncertainty(run):
    la, data = run
    for tag, row in data["films"].items():
        assert (
            abs(row["spectra"]["joint"]["d1_error_eV"]) <= la.la.old.rixs.FILMS[tag][2]
        )


def test_bath_can_move_peaks_but_preserves_local_moments(run):
    la, data = run
    # Removing a ligand changes D only in [[A,B],[B*,D]]. The two local
    # moments A and A^2+BB* are fixed, while H^3 contains B D B*.
    for tag in la.doped.DOPANTS:
        row = data["films"][tag]
        specs = row["spectra"]
        cases = [specs[x] for x in ("host", "average", *row["positions"])]
        for name in ("d1_eV", "d2_minus_d1_eV", "d1_sigma_eV"):
            assert np.ptp([s[name] for s in cases]) < 1e-8
        assert np.ptp([s["maximum_eV"] for s in cases]) > 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Atomic TDA has markedly smaller entrance error and more intensity in the scan",
)
def test_joint_outperforms_atomic_tda(run):
    la, data = run
    ref = json.loads((la.la.HERE / "la.json").read_bytes())
    for tag, row in data["films"].items():
        old = ref["films"][tag]["models"]["TDA"]
        new = row["spectra"]["joint"]
        assert abs(new["d1_error_eV"]) < abs(old["d1_error_eV"])
        assert new["window_fraction"] > old["window_fraction"]
        assert new["absolute"]["r"] > old["absolute"]["r"]
        assert new["absolute"]["R"] < old["absolute"]["R"]


def test_archive_rejects_swapped_site_labels(run, tmp_path):
    from docs.nist_poles import film

    la, _ = run
    meta = json.loads((la.HERE / "la.json").read_bytes())
    positions = meta["films"]["lcco"]["positions"]
    a, b = positions["1"], positions["21"]
    a["bath_eV"], b["bath_eV"] = b["bath_eV"], a["bath_eV"]
    (tmp_path / "la.json").write_text(json.dumps(meta))
    (tmp_path / "la_bath.npz").write_bytes((la.HERE / "la_bath.npz").read_bytes())
    with pytest.raises(ValueError, match="wrong bath site"):
        film.load(tmp_path)


def test_joint_gate_against_former_even_mesh(run):
    la, data = run
    ref = la.even.merged(json.loads((la.even.HERE / "even.json").read_bytes())["films"])
    old_mae = np.mean(
        [abs(r["even50"]["spectrum"]["d1_error_eV"]) for r in ref.values()]
    )
    assert data["summary"]["joint"]["mae_eV"] < old_mae
    for tag, row in data["films"].items():
        new = row["spectra"]["joint"]
        old = ref[tag]["even50"]["spectrum"]
        assert new["absolute"]["r"] > old["absolute"]["r"]
        assert new["absolute"]["R"] < old["absolute"]["R"]
        assert new["window_fraction"] > old["window_fraction"]
