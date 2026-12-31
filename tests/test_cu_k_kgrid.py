"""Numerical and scheduler controls for acceleration of the Cu K series."""

import warnings

import numpy as np
import pytest
from scipy.linalg import lapack
from threadpoolctl import threadpool_limits

from atomx.scattering import reciprocal as rec
from scripts import cu_k_satellite_predict as driver


def test_options_do_not_drop_requested_physics():
    for workers in [0, 5, True, 1.5]:
        with pytest.raises(ValueError, match="workers"):
            driver.predict([10], workers=workers)
    with pytest.raises(ValueError, match="refine"):
        driver.predict([10], refine="no")
    with pytest.raises(ValueError, match="process"):
        driver.predict([10], workers=1, executor="process")
    with pytest.raises(ValueError, match="thread"):
        driver.predict([10], workers=2, executor="auto")
    with pytest.raises(ValueError, match="reciprocal"):
        driver.cu.propagate_series(None, [10], "direct", refine=True)
    with pytest.raises(ValueError, match="boolean"):
        rec.cubic_k_edge_series(None, None, None, refine=1)


def test_k_grid_preserves_repeats_phase_and_temperature_order(monkeypatch):
    # Exercise real signed, damped K-edge inputs on a short nonsorted grid.
    # The small fixture still includes all 177 sites, all angular channels
    # and all 198596 paths. Slice only the independent wave numbers.
    (xyz, p, d, decay), triplet = driver.inputs()
    index = [0, 10, 30, 90, 30]
    data = xyz, p[index], d[index], decay[index]
    t = [11.0, 293.0, 11.0]
    original = driver.cu.closed_paths.closed_paths_temperatures
    calls = []

    def tracked(*args, **kwargs):
        calls.append(len(args[1]))
        return original(*args, **kwargs)

    monkeypatch.setattr(driver.cu.closed_paths, "closed_paths_temperatures", tracked)
    with threadpool_limits(limits=1, user_api="blas"):
        serial = driver._returns(data, triplet[index], t, 1, False)
        split = driver._returns(data, triplet[index], t, 2, False)
        parallel = driver._returns(
            data, triplet[index], t, 4, hasattr(lapack, "csytrs")
        )
    assert calls == [5, 5, 5]
    spectra = []
    for seq, rows, bend in [serial, split, parallel]:
        assembled = []
        for path, result in zip(seq, rows, strict=True):
            np.testing.assert_array_equal(result.k, p[index])
            assembled.append(driver.cu.shells.assemble(xyz, result, path)["chi"])
            assert result.residual.max() < 1e-13
        spectra.append(np.stack(assembled) + bend)
        np.testing.assert_array_equal(rows[0].full, rows[-1].full)
        assert not np.array_equal(rows[0].full, rows[1].full)
        np.testing.assert_array_equal(bend[0], bend[-1])
    for observed in spectra[1:]:
        np.testing.assert_allclose(observed, spectra[0], atol=1e-12, rtol=0)
    for ref, out in zip(serial[1], parallel[1], strict=True):
        np.testing.assert_allclose(out.single, ref.single, atol=1e-12, rtol=0)
        np.testing.assert_allclose(out.full, ref.full, atol=1e-12, rtol=0)
    np.testing.assert_allclose(serial[2], parallel[2], atol=1e-12, rtol=0)


def test_spawned_blocks_preserve_wave_number_order_and_all_paths():
    (xyz, p, d, decay), triplet = driver.inputs()
    index = [90, 0, 30, 90]
    data = xyz, p[index], d[index], decay[index]
    args = data, triplet[index], [293.0, 11.0]
    with threadpool_limits(limits=1, user_api="blas"):
        serial = driver._returns(*args, 1, False)
        spawned = driver._returns(*args, 2, False, executor="process")
    for a, b in zip(serial[0], spawned[0], strict=True):
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=0)
    for a, b in zip(serial[1], spawned[1], strict=True):
        np.testing.assert_array_equal(b.k, p[index])
        np.testing.assert_allclose(a.single, b.single, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a.full, b.full, atol=1e-12, rtol=0)
        assert b.residual.max() < 1e-13
    np.testing.assert_allclose(serial[2], spawned[2], atol=1e-12, rtol=0)


def test_worker_identity_and_parent_retry_policy():
    with pytest.raises(RuntimeError, match="source"):
        driver._init_process({})

    def retried():
        warnings.warn("refinement failed, retrying", RuntimeWarning, stacklevel=2)
        return 42

    payload = driver._process_call(retried)
    with pytest.warns(RuntimeWarning, match="retrying"):
        assert driver._receive(payload) == 42
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="retrying"):
            driver._receive(payload)


@pytest.mark.skipif(not hasattr(lapack, "csytrs"), reason="requires LAPACK csytrs")
def test_refine_complex_reciprocity_and_retry(monkeypatch):
    # A non-diagonal, complex symmetric orbit metric. Complex phases must
    # survive both the solve and the bilinear contraction.
    h = np.array([[0.13j, 0.11 + 0.33j, 0.81j], [0, 0.77j, 2.47], [0, 0, 1.40j]])
    b = np.array([0.4j, 0.23 + 0.17j, 0.23 + 0.17j])
    g = np.array([1, 8j, 8j])
    order = np.array([0, 2, 1])
    work = int(rec.zsysv_lwork(len(b), lower=1)[0].real)
    s = b * h[0]
    a = np.diag(g)[:, order] - b[:, None] * (h + np.triu(h, 1).T) * b
    expected = s @ np.linalg.solve(a, s)
    actual = rec._solve(h.copy(), b, order, g, work, refine=True)
    assert actual[1] == pytest.approx(expected, abs=1e-13, rel=0)
    assert actual[2] < 1e-13
    # A correction that never reduces the residual must trigger fresh
    # double precision factorization of the uncorrupted original system.
    calls = []

    def stagnant(a, piv, rhs, **kwargs):
        calls.append(1)
        return np.zeros_like(rhs), 0

    monkeypatch.setattr(lapack, "csytrs", stagnant)
    with pytest.warns(RuntimeWarning, match="retrying"):
        fallback = rec._solve(h.copy(), b, order, g, work, refine=True)
    assert len(calls) == 4
    assert fallback == rec._solve(h.copy(), b, order, g, work)


def test_no_implicit_solver_change_when_csytrs_is_missing(monkeypatch):
    monkeypatch.delattr(lapack, "csytrs", raising=False)
    with pytest.raises(ImportError, match="csytrs"):
        rec._refine(None, None, None, 1)


@pytest.mark.parametrize("count", [1, 2, 3, 10])
def test_full_refined_schedule_covers_all_points_once(monkeypatch, count):
    """Include the one-temperature case where no fourth k block is needed."""
    from concurrent.futures import Future

    p = np.arange(1.0, 92.0)
    t = np.arange(count)
    graph = []

    class Immediate:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, job):
            future = Future()
            future.set_result(fn(job))
            return future

    def paths(xyz, wave, delta, decay, **kwargs):
        np.testing.assert_array_equal(wave, p)
        graph.append("paths")
        return "shared"

    def block(data, phases, temps, refine):
        _, wave, delta, decay = data
        assert graph and refine and wave.size
        graph.append("k")
        np.testing.assert_array_equal(temps, t)
        for values in (phases, delta, decay):
            np.testing.assert_array_equal(values, wave)
        rows = [
            driver.cu.real_space.KEdgeModulation(wave, wave, wave, wave, 1929)
            for _ in temps
        ]
        return rows, temps[:, None] + wave

    monkeypatch.setattr(driver, "ProcessPoolExecutor", lambda **kw: Immediate())
    monkeypatch.setattr(driver.cu.closed_paths, "closed_paths_temperatures", paths)
    monkeypatch.setattr(driver, "_block", block)
    seq, rows, bends = driver._returns(
        (None, p, p, p), p, t, workers=4, refine=True, executor="process"
    )
    assert seq == "shared" and graph == ["paths"] + ["k"] * (3 if count == 1 else 4)
    for row in rows:
        np.testing.assert_array_equal(row.full, p)
    np.testing.assert_array_equal(bends, t[:, None] + p)
