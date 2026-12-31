"""Signed static exchange, box-pole removability and matched KLL measurements."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.special import spherical_jn

from atomx.angular.csf_hamiltonian import two_body_angular
from atomx.constants import C_SQ, HARTREE_EV
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.convol import ConvolCache, compute_exchange_matrix_cell
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.bspline.evaluate import eval_P, eval_Q
from atomx.properties.transitions.auger_dispersion import retarded_self_energy
from atomx.properties.transitions.auger_exchange import (
    exchange_block,
    matched_continuum,
)
from docs.nist_next import aug


def small_mesh(radius=4.0):
    k = 9
    t = np.r_[np.zeros(k), np.linspace(0.0, radius, 49)[1:], np.full(k - 1, radius)]
    return prepare_bspline_data(t, len(t) - k, k, n_gauss=14, kinetic_balance=True)


@pytest.mark.parametrize("kap,shell", [(-1, -1), (-2, -2), (2, -2), (-3, 1)])
def test_static_exchange_trace_and_mixed_blocks(kap, shell):
    ws = small_mesh()
    n = ws["ns"]
    cache = ConvolCache(ws)
    rng = np.random.default_rng(428)
    p, q = rng.standard_normal((2, n))
    p[-1] = 0
    matrix = exchange_block(ws, cache, kap, shell, p, q)
    # Independent magnetic trace with dense, non-factorized Slater cells.
    terms = {}
    for a in range(1 - 2 * abs(kap), 2 * abs(kap), 2):
        for b in range(1 - 2 * abs(shell), 2 * abs(shell), 2):
            for rank, v in two_body_angular(kap, a, shell, b, shell, b, kap, a):
                terms[rank] = terms.get(rank, 0.0) + v / (4 * abs(kap * shell))
    ref = np.zeros_like(matrix)
    for rank, coef in terms.items():
        pp, qq, pq, qp = compute_exchange_matrix_cell(p, q, p, q, ws, rank, cache=cache)
        ref += coef * np.block([[pp, pq], [qp, qq]])
    cache.release_shared_banks()
    np.testing.assert_allclose(matrix, ref, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-13)
    assert np.max(abs(matrix[:n, n:])) > 1e-7
    assert np.min(np.linalg.eigvalsh(matrix)) > -1e-10


@pytest.mark.parametrize("kap", aug.KAPPAS)
def test_energy_normalized_free_wave_at_and_around_box_pole(kap):
    ws = small_mesh()
    n = ws["ns"]
    h, s = build_dirac_matrices(n, kap, 0, ws)
    keep = np.r_[1 : n - 1, n + 1 : 2 * n]
    ix = np.ix_(keep, keep)
    eig, _ = eigh(h[ix], s[ix])
    pole = eig[eig > 0][0]
    energies = np.array([0.125, pole - 1e-8, pole, pole + 1e-8])
    result = matched_continuum(ws, h, s, kap, 0.0, energies, np.empty((2 * n, 0)))
    r = np.linspace(0.01, 4.0, 31)
    ell = kap if kap > 0 else -kap - 1
    small_ell = ell - np.sign(kap)
    for i, e in enumerate(energies):
        p = np.sqrt(e * (2 + e / C_SQ))
        a = np.sqrt((2 + e / C_SQ) / (np.pi * p))
        x = p * r
        expected = (
            a
            * x
            * np.array(
                [
                    spherical_jn(ell, x),
                    np.sign(kap)
                    * np.sqrt(e / (e + 2 * C_SQ))
                    * spherical_jn(small_ell, x),
                ]
            )
        )
        coeff = result.coefficients[:, i]
        actual = np.array([eval_P(coeff[:n], ws, r), eval_Q(coeff[n:], ws, r)])
        orientation = np.sign(np.cos(result.phase[i]))
        np.testing.assert_allclose(actual * orientation, expected, atol=2e-8, rtol=1e-7)
        assert abs(np.sin(result.phase[i])) < 1e-8


def test_projected_equation_excludes_rank_one_occupied_perturbation():
    ws = small_mesh()
    n = ws["ns"]
    h, s = build_dirac_matrices(n, -1, 0, ws)
    occ = np.zeros((2 * n, 1))
    occ[8:14, 0] = 1.0
    occ /= np.sqrt((occ.T @ s @ occ).item())
    perturbation = s @ occ @ occ.T @ s
    energies = np.array([0.4, 1.8])

    def solve(ham, columns):
        return matched_continuum(ws, ham, s, -1, 0.0, energies, columns)

    a = solve(h, occ)
    b = solve(h - perturbation, occ)
    np.testing.assert_allclose(occ.T @ s @ b.coefficients, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.exp(2j * a.phase), np.exp(2j * b.phase), atol=1e-10)
    raw = solve(h - perturbation, occ[:, :0])
    assert np.max(abs(np.sin(raw.phase - a.phase))) > 1e-3
    with pytest.raises(ValueError, match="dependent"):
        solve(h, np.column_stack([occ, occ]))


def test_direct_bordered_equation_with_nonlocal_term():
    """An independent one-energy KKT solve, compared up to a real sign."""
    ws = small_mesh()
    n = ws["ns"]
    h, s = build_dirac_matrices(n, -1, 0, ws)
    occ = np.zeros((2 * n, 1))
    occ[3:12, 0] = np.arange(1, 10)
    occ[n + 4 : n + 12, 0] = np.arange(8, 0, -1) * 0.02
    occ /= np.sqrt((occ.T @ s @ occ).item())
    cache = ConvolCache(ws)
    h -= 2 * exchange_block(ws, cache, -1, -1, occ[:n, 0], occ[n:, 0])
    cache.release_shared_banks()
    energy = 1.5
    y = matched_continuum(ws, h, s, -1, 0, [energy], occ).coefficients[:, 0]
    keep = np.r_[1 : n - 1, n + 1 : 2 * n]
    normal = (s @ occ)[keep]
    a = (h - energy * s)[np.ix_(keep, keep)]
    bordered = np.block([[a, normal], [normal.T, np.zeros((1, 1))]])
    rhs = np.zeros(len(bordered))
    surface = np.flatnonzero(keep == ws["nsp"] - 1).item()
    rhs[surface] = 1.0
    solution = np.linalg.solve(bordered, rhs)
    # Match the endpoint by the explicit l=0 free exterior functions.
    p = np.sqrt(energy * (2 + energy / C_SQ))
    x = 4.0 * p
    u = np.sqrt(energy / (energy + 2 * C_SQ))
    sine, cosine = np.sin(x), np.cos(x)
    ext = np.array(
        [[sine, cosine], [u * (cosine - sine / x), -u * (sine + cosine / x)]]
    )
    norm = np.linalg.norm(np.linalg.solve(ext, solution[[surface, -2]]))
    expected = solution[:-1] * np.sqrt((2 + energy / C_SQ) / (np.pi * p)) / norm
    aligned = np.sign(y[keep] @ expected) * y[keep]
    np.testing.assert_allclose(aligned, expected, rtol=1e-7, atol=2e-8)


def test_input_guards():
    ws = small_mesh()
    n = ws["ns"]
    p = np.zeros(n)
    with pytest.raises(ValueError, match="grid"):
        exchange_block(ws, ConvolCache(small_mesh(3.0)), -1, -1, p, p)
    with pytest.raises(ValueError, match="padded"):
        exchange_block(ws, ConvolCache(ws), -1, -1, p + 1, p)
    h, s = build_dirac_matrices(n, -1, 0, ws)
    empty = np.empty((2 * n, 0))
    for e in ([-1.0], [0.0], [np.nan], [], [1j]):
        with pytest.raises(ValueError, match="positive"):
            matched_continuum(ws, h, s, -1, 0.0, e, empty)
    h[7, 4] += 0.1
    with pytest.raises(ValueError, match="Hermitian"):
        matched_continuum(ws, h, s, -1, 0.0, [1.0], empty)


def archive():
    return json.loads(Path(aug.__file__).with_suffix(".json").read_bytes())


def test_panel_replay_and_units():
    data = archive()
    assert data["summary"] == aug.report(data["cases"])
    assert data["summary"]["numerical_pass"]
    assert data["summary"]["smaller_error_than_previous"]
    a = aug.sources()
    for key in (
        "docs/nist_next/aug.py",
        "src/atomx/properties/transitions/auger_exchange.py",
    ):
        assert data["sources"][key] == a[key]
    grid = data["grid"]
    e = np.array(grid["energy_Ha"]) * HARTREE_EV
    w = np.array(grid["weights_Ha"]) * HARTREE_EV
    for run in data["cases"].values():
        for model in run["primary"]["models"].values():
            aug.previous.extract(model)
            for row in model["channels"].values():
                width = sum(v["width_eV"] for v in row["partial"].values())
                sigma = retarded_self_energy(
                    e,
                    row["gamma_eV"],
                    w,
                    shell=row["kinetic_eV"],
                    on_shell_width=width,
                    cutoff=2048 * HARTREE_EV,
                )
                np.testing.assert_allclose(
                    [sigma.real, sigma.imag, -sigma.real],
                    [
                        row["sigma"][k]
                        for k in ("hole_real_eV", "hole_imag_eV", "electron_real_eV")
                    ],
                    atol=1e-10,
                    rtol=0.0,
                )
    bad = data["cases"]
    bad["Ne_K"]["primary"]["models"]["exchange"]["channels"].popitem()
    with pytest.raises(ValueError, match="incomplete"):
        aug.report(bad)


def test_neon_live_static_exchange():
    state, info = aug.previous.solve("Ne", 120, ())
    saved = archive()["cases"]["Ne_ground"]
    assert saved["bound"]["ground"]["energy_Ha"] == pytest.approx(
        info["energy_Ha"], rel=0, abs=1e-8
    )
    ws = aug.mesh(12.0, 0.028)
    cache = ConvolCache(ws)
    prepared = aug.representation(state, ws)
    pair = (aug.previous.L[0], aug.previous.L[1])
    key = aug.previous.label(pair)
    eps = info["orbital_Ha"]
    energy = -eps["1s1/2"] + eps["2s1/2"] + eps["2p1/2"]
    k = 1
    waves, diag = aug.radial_block(ws, cache, prepared, k, pair, np.array([energy]))
    cache.release_shared_banks()
    coeff = aug.kll_angular(-1, 1)[k]
    for name, y in waves.items():
        ref = saved["primary"]["models"][name]["channels"][key]["partial"][str(k)]
        width = (
            2 * np.pi * HARTREE_EV * np.sum((coeff @ (prepared[3][pair].T @ y)) ** 2)
        )
        assert width == pytest.approx(ref["width_eV"], abs=1e-8)
    assert diag["exchange"]["residual"] < 1e-6


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="static-exchange KLL still above Ne Auger width",
)
def test_ne_width_gate():
    assert archive()["summary"]["within_experiment"]
