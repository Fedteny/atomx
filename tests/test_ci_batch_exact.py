"""Exact pair contraction in real DC CI, including core holes and phases."""

from itertools import combinations

import numpy as np
import pytest

from atomx.config.csf import enumerate_jj_csfs, enumerate_jj_orbital_space
from atomx.methods.ci_blocks import plan_ci_blocks, solve_ci_blocks
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.methods.mbpt import build_virtual_basis
from atomx.numerics.bspline.convol import compute_slater_fk_cell
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices
from atomx.physics.csf.batched_ci import _graph
from atomx.physics.csf.matrix import build_ci_matrix


@pytest.fixture(scope="module")
def system():
    core = DFSolver(Z=4, subshells=[Subshell(1, -1, 2)], ns=35, ks=7).solve()
    assert core.converged
    orbitals = {key: pair[:2] for key, pair in core.orbitals_by_subshell().items()}
    for k in (-1, 1, -2):
        _, band = build_virtual_basis(core, k, e_max=50., potential_mode="VN",
                                      orthogonal_to_occupied=True)
        orbitals[2, k] = tuple(band[0][:2])
        if k == -1:
            orbitals[3, k] = tuple(band[1][:2])
    configs = ("1s2 2s2", "1s2 2s1 3s1", "1s2 2p2", "1s1 2s1 2p2",
               "1s1 2s1 2p1 3s1", "1s2 2s1 2p1")
    csfs = tuple(c for cfg in configs for c in enumerate_jj_csfs(cfg))[::-1]
    return csfs, orbitals, core


def _solve(system, **options):
    csfs, orbitals, core = system
    return solve_ci_blocks(csfs, orbitals, core._bsp_data, 4, 35, engine="batched",
                           nuclear_potential=core._nuclear_potential, **options)


def test_closed_shell_energy_is_two_dirac_terms_plus_one_monopole(system):
    _, orbitals, core = system
    wave = orbitals[1, -1]
    vec = np.concatenate(wave)
    h, s = build_dirac_matrices(35, -1, 4, core._bsp_data, core._nuclear_potential)
    f0 = compute_slater_fk_cell(*wave, *wave, core._bsp_data, 0)
    expected = 2 * (vec @ h @ vec) / (vec @ s @ vec) + f0
    result = _solve((enumerate_jj_csfs("1s2"), {(1, -1): wave}, core))
    np.testing.assert_allclose(result.blocks[0].hamiltonian_Ha, [[expected]], rtol=0, atol=1e-13)


def test_all_signed_elements_roots_and_mutated_phase(system):
    csfs, orbitals, core = system
    reference = build_ci_matrix(csfs, orbitals, sorted(orbitals), core._bsp_data, 4, 35,
                                nuclear_potential=core._nuclear_potential)
    original = _solve(system)
    changed = dict(orbitals)
    changed[3, -1] = tuple(-part for part in changed[3, -1])
    rephased = _solve((csfs, changed, core))
    assert original.radial_binding != rephased.radial_binding
    assert original.csf_identities == rephased.csf_identities
    assert original.radial_diagnostics["matrix_builds"] == 1
    assert original.resource_plan["spinor_payload_bytes"] == 8 * (12**2 + 12**4)
    signs = np.array([(-1.)**sum(int(sh.occupation) for sh in c.subshells
                                 if (sh.n, sh.kappa) == (3, -1)) for c in csfs])
    transformed = signs[:, None] * reference * signs[None, :]
    assert np.max(abs(transformed - reference)) > 1e-5
    for solved, expected in ((original, reference), (rephased, transformed)):
        actual = np.zeros_like(reference)
        for block in solved.blocks:
            positions = np.ix_(block.indices, block.indices)
            actual[positions] = block.hamiltonian_Ha
            np.testing.assert_allclose(block.energies_Ha, np.linalg.eigvalsh(expected[positions]),
                                       atol=5e-13, rtol=0)
            np.testing.assert_allclose(expected[positions] @ block.coefficients,
                                       block.coefficients * block.energies_Ha, atol=5e-13, rtol=0)
            assert block.gram_defect < 1e-12
        np.testing.assert_allclose(actual, expected, atol=5e-13, rtol=0)


def test_budget_and_model_rejections_before_assembly(system):
    csfs, orbitals, core = system
    with pytest.raises(MemoryError, match="bytes exceeds cap"):
        _solve(system, memory_bytes=plan_ci_blocks(csfs)["estimated_peak_bytes"])
    with pytest.raises(ValueError, match="determinant"):
        _solve(system, max_determinants=1)
    with pytest.raises(ValueError, match="reference"):
        _solve(system, spinor_reference_keys=((1, -1),))
    large = enumerate_jj_orbital_space([(n, -1) for n in range(1, 18)], 1)
    with pytest.raises(MemoryError, match="32 spinors"):
        _solve((large, {}, core))
    bad = dict(orbitals)
    bad[2, -1] = bad[1, -1]
    with pytest.raises(ValueError, match="orthonormal"):
        _solve((csfs, bad, core))
    bad[2, -1] = tuple(1j * part for part in orbitals[2, -1])
    with pytest.raises(ValueError, match="real"):
        _solve((csfs, bad, core))


@pytest.mark.parametrize("fallback", [False, True])
def test_both_graph_builders_keep_all_directed_singles_doubles_and_diagonal(monkeypatch, fallback):
    if fallback:
        monkeypatch.delattr(np, "bitwise_count", raising=False)
    masks = [sum(1 << i for i in bits) for bits in combinations((0, 1, 2, 3, 4, 31), 3)]
    ptr, columns = _graph(np.array(masks, np.uint64))
    for i, mask in enumerate(masks):
        expected = [j for j, other in enumerate(masks) if (mask ^ other).bit_count() <= 4]
        np.testing.assert_array_equal(columns[ptr[i]:ptr[i+1]], expected)
