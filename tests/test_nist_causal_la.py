"""Spectral positivity, static charge contractions and experimental La gates."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.linalg import eigvalsh

from atomx.properties.transitions.ligand_reaction import transfer_reaction
from atomx.properties.transitions.ligand_window import fraction_limits, spectral_matrix

HERE = Path(__file__).resolve().parents[1] / "docs" / "nist_causal"


def test_off_diagonal_compressed_resolvent_and_metric():
    rng = np.random.default_rng(108)

    def z(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    e = np.array([1.3, 1.3, 1.7, 2.5, 3.4, 3.8])
    n = np.linalg.qr(z((6, 2)))[0]
    b = z((6, 3))
    x = np.linspace(1.15, 2.21, 281)
    g = (0.081, 0.43)
    k = spectral_matrix(x, e, n, b, g)
    gamma = g[1] * np.eye(6) + (g[0] - g[1]) * n @ n.conj().T
    expected = []
    for loss in x:
        inv_b = np.linalg.solve(np.diag(loss - e) + 1j * gamma, b)
        expected.append(inv_b.conj().T @ gamma @ inv_b / np.pi)
    np.testing.assert_allclose(k, expected, rtol=0, atol=1e-12)
    assert np.max(abs(k[:, 0, 1].imag)) > 0.4 and np.linalg.eigvalsh(k).min() > 0
    gram = b.conj().T @ b
    limits = fraction_limits(x, k, gram)
    assert 0 < limits[0] < limits[1] < 1
    # Simultaneously change the coherent source basis and the degenerate H frame.
    a = z((3, 3))
    u = np.eye(len(e), dtype=complex)
    u[:2, :2] = np.linalg.qr(z((2, 2)))[0]
    rotated = spectral_matrix(x, e, u @ n, u @ b @ a, g)
    np.testing.assert_allclose(rotated, a.conj().T @ k @ a, atol=2e-12, rtol=0)
    np.testing.assert_allclose(
        fraction_limits(x, rotated, a.conj().T @ gram @ a), limits, atol=1e-12, rtol=0
    )
    for bad in (n * 2, n[:5], n * np.nan):
        with pytest.raises(ValueError):
            spectral_matrix(x, e, bad, b, g)
    for bad in (-k, k + 1j, k[:10]):
        with pytest.raises(ValueError):
            fraction_limits(x, bad, gram)
    with pytest.raises(ValueError):
        fraction_limits(x, k, np.zeros_like(gram))


def test_static_transfer_dense_pair_oracle_and_gauge():
    rng = np.random.default_rng(117)
    q, h, v = 9, 3, 4

    def charge(n):
        a = rng.normal(size=(q, n, n))
        return (a + a.swapaxes(-2, -1)) / 2

    p, f = charge(h), charge(v)
    b = rng.normal(size=(q, 2, 3)) * 0.2
    d = rng.uniform(0.05, 2, size=b.shape[1:])
    full, remote, error = transfer_reaction(p, f, b, d)
    pairs = b.reshape(q, -1)
    # Independent solve in pair space, explicit neutral operator and all intermediates.
    response = pairs @ np.linalg.solve(
        np.diag(d.ravel()) + 4 * pairs.T @ pairs, pairs.T
    )
    neutral = np.array(
        [
            np.kron(np.eye(h), fi) - np.kron(pi.T, np.eye(v))
            for pi, fi in zip(p, f, strict=True)
        ]
    )
    for op, result in ((neutral, full), (f, remote)):
        oracle = -2 * np.einsum("ajk,ab,bkl->jl", op, response, op)
        np.testing.assert_allclose(result, oracle, rtol=0, atol=1e-12)
        assert np.linalg.eigvalsh(result)[-1] < 0
    assert error < 1e-12 and np.max(np.abs(full[:v, v:])) > 0.1
    shift = rng.normal(size=(q, 1, 1))
    same, changed, _ = transfer_reaction(
        p + shift * np.eye(h), f + shift * np.eye(v), b, d
    )
    np.testing.assert_allclose(full, same, atol=1e-12, rtol=0)
    assert np.linalg.norm(changed - remote) > 1
    for bad in (d * 0, d * np.nan, -d, d[:, 1:]):
        with pytest.raises(ValueError):
            transfer_reaction(p, f, b, bad)
    with pytest.raises(ValueError):
        transfer_reaction(p + 1j, f, b, d)
    with pytest.raises(ValueError):
        transfer_reaction(p + np.triu(np.ones((h, h))), f, b, d)


def test_certificate_exact_for_single_shape():
    pytest.importorskip("pyscf")
    from docs.nist_causal.la_bound import bound, contraction

    x = np.array([-0.3, 0.1, 0.7, 2.2])
    y = np.array([0.1, 0.9, 0.6, 0.4])
    t = np.array([0.2, 0.3, 0.8, 0.6])
    t /= trapezoid(t, x)
    kernel = t[:, None, None] * np.array([[1, 0.2j], [-0.2j, 2]])
    lower, w, a = contraction(x, y, t, kernel)
    y /= trapezoid(y, x)
    np.testing.assert_allclose(
        lower, np.sum((y - t) ** 2) / (y @ y), rtol=0, atol=1e-12
    )
    assert bound(y, np.zeros_like(y), w, a) == 0
    with pytest.raises(ValueError):
        bound(y, y - t, w * 0, a)


@pytest.fixture(scope="module")
def record():
    return json.loads((HERE / "la.json").read_bytes())


def test_source_and_stationarity(record):
    pytest.importorskip("pyscf")
    from docs.nist_causal import la_report as replay

    assert record["sources"] == replay.sources()
    assert record["gas"] == replay.film.load()["gas"]
    assert (
        sum(len(group) for site in record["sites"].values() for group in site.values())
        == 73
    )
    raw = replay.la.scan_rows()
    for tag in replay.TAGS:
        for mode, group in record["sites"][tag].items():
            assert len(group) == (1 if tag == "lco" else 11)
            for row in group.values():
                assert row["residual_eV"] < 1e-8
                assert row["data_sha256"] == raw[tag][0]["data_sha256"]
                replay.check_profile(raw[tag], row)
            averaged = replay.average(raw[tag], group)
            for k in ("d1_eV", "normalized_profile", "window_fraction"):
                np.testing.assert_allclose(
                    averaged[k], record["films"][tag][mode][k], rtol=0, atol=1e-11
                )
        st = record["fragments"][tag + "_static"]
        assert max(st["fragment_delta"].values()) == 0
        assert st["response_pairs"] == 45 * 288 and st["response_residual"] < 1e-9
        assert st["ground"]["gradient_Ha"] < 1e-5 and st["range_eV"][1] <= 1e-8
        assert record["fragments"][tag + "_3_3"]["quadrature_error_eV"] < 1e-4
    for mode, cert in record["certificates"].items():
        replay.check_certificate(raw["lco"], record["sites"]["lco"][mode]["host"], cert)
    assert replay.summary(record["films"]) == record["means"]


def test_positive_source_exclusion_and_transfer_isolation(record):
    site = record["sites"]["lco"]
    assert record["legacy_lco_recomputed"]
    old = record["films"]["lco"]["previous"]
    for key in ("normalized_profile", "window_fraction", "d1_eV"):
        np.testing.assert_allclose(
            site["0_3"]["host"][key], old[key], rtol=0, atol=1e-10
        )
    for mode, cert in record["certificates"].items():

        def matrix(k, cert=cert):
            re, im = np.array(cert[k])
            return re + 1j * im

        limits = eigvalsh(matrix("area"), matrix("full"))[[0, -1]]
        np.testing.assert_allclose(
            site[mode]["host"]["limits"], limits, rtol=0, atol=1e-10
        )
        assert cert["lower_R"] > record["films"]["lco"]["previous"]["absolute"]["R"]
    for state in record["radius"]["states"].values():
        assert state["shells"]["0"]["overlap_fraction"] < 0.3
        assert (
            min(state["shells"][z]["overlap_fraction"] for z in ("2", "3", "4")) > 0.99
        )
    a, b = site["local"]["host"], site["block"]["host"]
    np.testing.assert_allclose(a["d1_eV"], b["d1_eV"], rtol=0, atol=1e-10)
    for k in ("local_sigma_eV", "transfer_sigma_eV"):
        np.testing.assert_allclose(a["d1"][k], b["d1"][k], rtol=0, atol=1e-10)
    assert a["window_fraction"] < 0.25 and b["window_fraction"] > 0.65


def test_local_cost_matches_production_inputs(record):
    cost = record["cost"]
    assert cost["fragment_sha256"] == record["fragments"]["lco_static"]["file_sha256"]
    assert cost["full"]["residual"] < 1e-9
    for row in cost["rows"].values():
        assert row["pairs"] == 45 * 288
        assert row["max_diff_eV"] < 1e-9
        assert [t["kernel"] for t in row["times"]] == [
            "explicit",
            "transfer_reaction",
            "transfer_reaction",
            "explicit",
        ] * 2


@pytest.mark.parametrize("mode", ["dynamic", "full"])
@pytest.mark.xfail(
    strict=True, reason="The compact La orbital worsens measured window shapes"
)
def test_film_gate(record, mode):
    assert record["means"][mode]["mae_eV"] < record["means"]["previous"]["mae_eV"]
    for row in record["films"].values():
        a, b = row[mode], row["previous"]
        assert a["absolute"]["R"] < b["absolute"]["R"]
        assert a["absolute"]["r"] > b["absolute"]["r"]
        assert a["window_fraction"] > b["window_fraction"]


@pytest.mark.xfail(
    strict=True, reason="The fourth radial shell displaces the LCO window maximum"
)
def test_radial_peak_convergence(record):
    film = record["films"]["lco"]
    assert abs(film["dynamic"]["maximum_eV"] - film["3_4"]["maximum_eV"]) < 0.01
