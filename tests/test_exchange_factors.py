"""Signed four-block and end-to-end controls for the optional HF contraction."""

import numpy as np
import pytest

from atomx.methods.dirac_fock import DFSolver, DiracFock, neon_subshells
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.convol import ConvolCache, _convol_case4_t
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.numerics.bspline.knots import make_knots
from atomx.numerics.radial_metric import orbital_distance


def cache_on_grid(ns, order, kb):
    knots = make_knots(ns, order, 0.0125, 50.0)
    return ConvolCache(prepare_bspline_data(knots, ns, order, kinetic_balance=kb))


@pytest.mark.parametrize("block", ["pppp", "qqqq", "pqpq", "qpqp"])
@pytest.mark.parametrize(
    "ns,order,kb,rank", [(18, 7, False, 0), (50, 9, True, 6), (120, 7, True, 2)]
)
def test_signed_exchange_against_full_integrals(ns, order, kb, rank, block):
    cache = cache_on_grid(ns, order, kb)
    cache.release_shared_banks()
    rng = np.random.default_rng(1501 + rank)
    weights = np.array([0.0, -0.75, 0.3, 1e-18])
    left = rng.normal(size=(len(weights), ns))
    symmetric = block[0] == block[1]
    right = left if symmetric else rng.normal(size=left.shape)
    candidate = cache.exchange_from_orbitals(rank, block, left, right, weights)
    assert (rank, block) not in cache._cache and (rank, block, "T") not in cache._cache
    bank, _, _ = cache.get_rkb_t(rank, block)
    # Independent full density and the original, unscreened four-index integral.
    # Repeat after mutating a source to catch stale source-dependent caches.
    for trial in range(2):
        if trial:
            left[1, :] *= 0.25
            candidate = cache.exchange_from_orbitals(rank, block, left, right, weights)
        density = sum(
            w * np.outer(x, y) for w, x, y in zip(weights, left, right, strict=True)
        )
        full = _convol_case4_t(
            bank, density, ns, *bank.shape[:2], symmetric_output=symmetric
        )
        np.testing.assert_allclose(
            candidate, full, rtol=2e-13 if symmetric else 2e-12, atol=2e-12
        )
        if symmetric:
            np.testing.assert_array_equal(candidate, candidate.T)
    if kb and "p" in block:
        np.testing.assert_array_equal(
            candidate[-1] if block[0] == "p" else candidate[:, -1], 0.0
        )


def test_weak_mixed_outer_product_and_invalid_sources():
    ns = 42
    cache = cache_on_grid(ns, 7, True)
    left = np.zeros((1, ns))
    right = left.copy()
    left[0, 0] = right[0, -1] = 1
    contract = cache.exchange_from_orbitals
    tiny = contract(1, "pqpq", left, right, [-1e-24])
    unit = contract(1, "pqpq", left, right, [1.0])
    assert tiny[0, -1] < 0.0
    np.testing.assert_allclose(tiny, -1e-24 * unit, rtol=2e-15, atol=0)
    with pytest.raises(ValueError, match="identical"):
        contract(1, "pppp", left, right, [1])
    with pytest.raises(ValueError, match="matched"):
        contract(1, "pqpq", left[:, :-1], right, [1])
    with pytest.raises(TypeError, match="real"):
        contract(1, "pqpq", left, right, np.array([1j]))
    with pytest.raises(ValueError, match="finite"):
        contract(1, "pqpq", left, right, [np.nan])


def test_public_hf_routes_same_energy_and_occupied_spinors():
    def solve(mode):
        method = DiracFock(exchange_contraction=mode, basis_order=7)
        result = method.solve(
            10, neon_subshells(), tol=1e-8, max_iter=100, orbital_tolerance=1e-7
        )
        assert result.converged
        assert result.calculation_spec.numerics["exchange_contraction"] == mode
        return result

    a, b = solve("standard"), solve("orbital")
    assert abs(a.total_energy - b.total_energy) <= 1e-8
    assert a.orbital_energies.keys() == b.orbital_energies.keys()
    for k, energy in a.orbital_energies.items():
        assert abs(energy - b.orbital_energies[k]) <= 1e-8
    for kappa, orbitals in a.orbitals_raw.items():
        data = a._bsp_data
        _, metric = build_dirac_matrices(data["ns"], kappa, 10, data)
        for i, (p, q, occ) in enumerate(orbitals):
            pb, qb, other_occ = b.orbitals_raw[kappa][i]
            assert occ == other_occ
            assert orbital_distance(np.r_[p, q], np.r_[pb, qb], metric) <= 1e-7


def test_unsupported_exchange_routes_fail_loudly():
    with pytest.raises(ValueError, match="exchange_contraction"):
        DFSolver(10, neon_subshells(), exchange_contraction="invalid")
    with pytest.raises(ValueError, match="batch HF"):
        DFSolver(
            10, neon_subshells(), exchange="slater", exchange_contraction="orbital"
        )
    solver = DFSolver(10, neon_subshells(), exchange_contraction="orbital")
    with pytest.raises(ValueError, match="batch HF"):
        solver.solve(mode="orbital")
