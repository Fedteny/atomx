"""Check full Ce RPA response, Dyson derivatives and unchanged SCF identity."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from atomx.methods.mbpt_transitions import DiagonalSelfEnergy
from docs.branch_physics import ce_gwfast
from docs.branch_physics import ce_rankfast as fast


@pytest.mark.parametrize("n", [1, 3, 37, 75])
def test_signed_external_rows_and_static_resolvent(n):
    rng = np.random.default_rng(n)
    factors = rng.normal(size=(n, 4)) * 0.1
    matrix = factors @ factors.T
    gap = rng.uniform(0.5, 2, n)
    b = rng.normal(size=(5, n))
    b[-1] = b[0] - b[1]
    w, weight = fast._spectral(matrix, b, gap)
    e, u = ce_gwfast._screen(matrix.copy(), gap)
    np.testing.assert_allclose(w, e, atol=3e-14, rtol=2e-14)
    np.testing.assert_allclose(weight, (b @ u) ** 2, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(weight @ w, b**2 @ gap, rtol=1e-13, atol=1e-13)
    # Test interference reconstructed from the difference row, independently
    # of LAPACK's choice of eigenvectors. Nonzero imaginary frequency.
    roots = np.sqrt(gap)
    pencil = np.diag(gap**2 + 0.31) + 2 * roots[:, None] * matrix * roots[None, :]
    projected = b * roots
    expected = projected @ np.linalg.solve(pencil, projected.T)
    sampled = weight @ (w / (w**2 + 0.31))
    np.testing.assert_allclose(sampled, expected.diagonal(), atol=1e-12)
    assert (sampled[0] + sampled[1] - sampled[-1]) / 2 == pytest.approx(
        expected[0, 1], abs=1e-12
    )


def test_degenerate_space_and_invalid_rpa():
    gap = np.ones(5)
    b = np.arange(15.0).reshape(3, 5)
    v = np.array([1.0, 1.0, -1.0, 0.0, 1.0])
    k = 0.2 * np.outer(v, v)
    w, r = fast._spectral(k, b, gap)
    np.testing.assert_allclose(w[:4], 1.0, atol=1e-14)
    basis = b @ v / np.linalg.norm(v)
    np.testing.assert_allclose(
        r[:, :4].sum(1), np.sum(b * b, axis=1) - basis**2, atol=1e-12
    )
    np.testing.assert_allclose(r[:, 4] * w[4], basis**2, atol=1e-12)
    with pytest.raises(ArithmeticError, match="unstable"):
        fast._spectral(-k, b, gap)
    for bad in (-gap, gap * np.nan, gap.astype(complex)):
        with pytest.raises(ValueError):
            fast._spectral(k, b, bad)
    for d, e in [
        (np.zeros(5), np.ones(5)),
        (np.ones(1), np.ones(2)),
        (np.array([np.inf]), np.array([])),
    ]:
        with pytest.raises(ValueError, match="invalid"):
            fast._divide(d, e)


def test_chunked_root_in_both_time_orders():
    rng = np.random.default_rng(127)
    poles = np.r_[rng.uniform(-9, -2, 200), rng.uniform(0.6, 3, 235), 0.0]
    weights = rng.uniform(1e-5, 1e-4, len(poles))
    weights[-1] = 0
    ref, fast_model = [
        c(-0.35, poles, weights, "same") for c in (DiagonalSelfEnergy, fast._Stream)
    ]
    for fn in ("evaluate", "derivative"):
        a, b = getattr(ref, fn), getattr(fast_model, fn)
        for t in (-0.3, 0.12):
            assert a(t) == pytest.approx(b(t), rel=1e-13, abs=1e-15)
        with pytest.raises(ValueError, match="resonant"):
            b(poles[3])
        with pytest.raises(ValueError, match="finite"):
            b(np.nan)
    a, b = (m.solve_dyson((-0.65, -0.25)) for m in (ref, fast_model))
    assert a.energy_Ha == pytest.approx(b.energy_Ha, rel=0, abs=1e-13)
    assert a.residue == pytest.approx(b.residue, rel=0, abs=1e-14)
    with pytest.raises(ValueError, match="crosses"):
        fast_model.solve_dyson((-10.0, 0.0))


@pytest.mark.parametrize(
    ("ns", "workers"), [(True, 2), (132, True), (129, 2), (132, 0), (132, 7)]
)
def test_reject_changed_budget(ns, workers):
    with pytest.raises(ValueError):
        fast.solve(ns, workers)


def test_signed_pack_and_mixed_cancellation():
    from atomx.methods import closed_core_gw as gw
    from atomx.methods.dirac_fock import DFSolver, Subshell
    from docs.branch_physics import ce_multipole as mp

    d = DFSolver(Z=4, subshells=[Subshell(1, -1, 2.0)], ns=32, ks=7).bsp_data
    cache = mp._CommonGrid(d)
    rng = np.random.default_rng(3173)

    def channel(n):
        x, y = rng.normal(size=(2, d["ns"], n))
        p, q = rng.normal(size=(2, d["ns"]))
        return gw._Channels((p, q), tuple(range(n)), rng.normal(size=n), (x, y))

    inside = [channel(7), channel(5)]
    outside = [channel(3), channel(7)]
    a = mp._blocks(cache, 2, inside, outside)
    b = fast._blocks(cache, 2, inside, outside)
    for l, r in zip(a, b, strict=True):
        np.testing.assert_allclose(l, r, rtol=1e-12, atol=1e-10)
    v = outside[0]
    v.columns = (v.columns[0],) * 2
    v.anchor = (v.anchor[0], -v.anchor[0])
    packed = fast._density(outside, mp._pair_grid(d))
    np.testing.assert_array_equal(packed[:, :3], 0)
    v.angular = v.angular[:-1]
    with pytest.raises(ValueError, match="inconsistent"):
        fast._density(outside, mp._pair_grid(d))


@pytest.mark.skipif(
    sys.platform != "linux", reason="ce_rankfast fork benchmark requires Linux"
)
def test_live_gas_against_generic_and_multithreaded_core():
    # Multipole and reference code reject active parallel BLAS pools.
    # Pin a fresh Python process independent of the pytest session.
    code = """
import numpy as np
from docs.branch_physics import ce_rankfast as fast, ce_multipole as mp, ce_speed
x, g, diag, ref = mp.solve(50, 1)
for count in (1,2):
    y,h,test,r=fast.solve(50,count)
    ce_speed.check_ion(r,ref)
    np.testing.assert_allclose(test,diag,rtol=0,atol=1e-11)
    assert r['workers']==count
    assert r['max_moment_relative_error']<1e-10
    for key in x:
        np.testing.assert_array_equal(y[key],x[key])
    assert [(v['rank'],v['n_ph']) for v in ref['ranks']]==[(v['rank'],v['n_ph']) for v in r['ranks']]
"""
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(["src", "."]),
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
    )


def test_threaded_closed_core_component_order():
    from concurrent.futures import ThreadPoolExecutor

    from atomx.methods.dirac_fock import DFSolver, Subshell
    from docs.branch_physics import ce_multipole as mp

    shells = [
        Subshell(n=n, kappa=k, occupation=2.0 * abs(k))
        for n, k in [(1, -1), (2, -1), (2, 1), (2, -2), (3, -3)]
    ]
    solver = fast._Core(
        Z=30, subshells=shells, ns=100, ks=9, starting_potential="tfda", nuclear="point"
    )
    solver._convol_cache = mp._CommonGrid(solver.bsp_data)
    solver._precompute_angular_coefficients(None)
    rng = np.random.default_rng(12)
    orbitals = {}
    for shell in shells:
        orbitals.setdefault(shell.kappa, []).append(
            (*rng.normal(size=(2, 100)), shell.occupation)
        )
    with ThreadPoolExecutor(2) as solver.pool:
        for target in [0, 3, 4]:
            expected = DFSolver._build_hf_matrix_dbsr(solver, target, orbitals, True)
            actual = solver._build_hf_matrix_dbsr(target, orbitals, True)
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, b)
            # An in-place orbital change must invalidate every dependent block.
            orbitals[-1][0][0][10:15] *= -1
            changed = solver._build_hf_matrix_dbsr(target, orbitals, True)
            assert not np.array_equal(changed[0], actual[0])
