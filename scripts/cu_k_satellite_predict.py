"""Predict Cu K from compact electronic tables only. No reference spectra."""

import argparse
import json
import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts import cu_k_satellites as model
from scripts import tier2_cu_predict as cu

LOW = model.D / "low.json"
LOW_SHA = "e1ce732f9e4bbdf2c04cd4ec68133bf0bbd910c89f19c89a07dc8dfbc88be88e"


def inputs(low=LOW):
    if model.sha(low) != LOW_SHA:
        raise ValueError("threshold phase table changed")
    a = json.loads(low.read_text())
    if a["units"] != cu.TF_IDENTITY["units"]:
        raise ValueError("inconsistent units")
    b = cu._compact_tables(cu.TF_COMPACT)
    for name in (*cu.VECTORS, *cu.SITE_TABLES):
        key = "ip16_32_" + name
        np.testing.assert_allclose(a[name][-1], b[key][0], rtol=0, atol=1e-9)
        b[key] = np.concatenate([a[name][:-1], b[key]])
    k = b["ip16_32_k"]
    np.testing.assert_array_equal(k, np.arange(91) / 10)
    phases = np.stack([b["ip16_32_" + s] for s in cu.SITE_TABLES], axis=1)
    return cu.shells.electronic_inputs(b, 8, 12), phases


def sources():
    files = [Path(__file__), LOW, cu.TF_COMPACT, model.loss.POLES]
    files.extend(
        Path(m.__file__)
        for m in (
            model,
            model.sat,
            model.loss,
            cu,
            cu.bend,
            cu.closed_paths,
            cu.debye,
            cu.real_space,
            cu.reciprocal,
            cu.shells,
        )
    )
    return {p.name: model.sha(p) for p in files}


def _init_process(expected_sources):
    if sources() != expected_sources:
        raise RuntimeError("Cu worker source or inputs changed")
    # The pool owns this process until exit.
    threadpool_limits(limits=1, user_api="blas")


def _process_call(job):
    # The parent may have a stricter policy than a fresh Python interpreter.
    # Preserve the original complex128 retry and report its warning there.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        result = job()
    return result, [w.message for w in caught]


def _receive(payload):
    result, messages = payload
    for message in messages:
        warnings.warn(message, stacklevel=2)
    return result


def _block(data, phases, t, refine):
    _, p, _, decay = data
    rows = cu.propagate_series(data, t, "reciprocal", refine=refine)
    bends = []
    for temp, row in zip(t, rows, strict=True):
        np.testing.assert_array_equal(row.k, p)
        if row.channels != 1929 or row.residual.max() > 1e-9:
            raise ArithmeticError("Cu K full return failed")
        bends.append(cu.bend.correction(temp, p, phases, decay))
    return rows, np.stack(bends)


def _returns(electronic, phases, t, workers, refine, executor="thread"):
    """Enumerate paths once. Only independent k blocks may run out of order."""
    xyz, p, delta, decay = electronic
    paths = cu.closed_paths.closed_paths_temperatures
    options = dict(temperatures_K=t, half_length_A=8, max_legs=6)
    if workers == 1:
        sequence = paths(*electronic, **options)
        rows, bends = _block(electronic, phases, t, refine)
        return sequence, rows, bends

    if executor == "process":
        # Never fork a process with a live BLAS runtime. Each spawned process
        # builds its own immutable angular table and reuses it between blocks.
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_process,
            initargs=(sources(),),
        )
    else:
        cu.real_space._translation_coefficients(delta.shape[-1] - 1)
        pool = ThreadPoolExecutor(max_workers=workers)
    if executor == "process" and refine and len(p) == 91 and workers == 4:
        # The shared path enumeration costs about 21 (two temperatures)
        # or 5 (ten temperatures) refined k points. Queue the lighter
        # final block behind the shared job, without splitting that job.
        shared = min(len(p) // (workers - 1), round(45 / len(t)))
        edges = np.rint(np.arange(workers) * (len(p) + shared) / workers).astype(int)
        edges = np.unique(np.append(edges, len(p)))
    else:
        blocks = 2 * workers - int(executor == "process" and len(t) <= 2)
        edges = np.linspace(0, len(p), min(blocks, len(p)) + 1, dtype=int)

    def submit(fn, *args, **kwargs):
        if executor == "process":
            future = pool.submit(_process_call, partial(fn, *args, **kwargs))
            return lambda: _receive(future.result())
        return pool.submit(fn, *args, **kwargs).result

    with threadpool_limits(limits=1, user_api="blas"), pool:
        pending = submit(paths, *electronic, **options)
        jobs = []
        for i, j in zip(edges[:-1], edges[1:], strict=True):
            data = xyz, p[i:j], delta[i:j], decay[i:j]
            jobs.append(submit(_block, data, phases[i:j], t, refine))
        parts, bends = zip(*(job() for job in jobs), strict=True)
        sequence = pending()
    # Join by input index before applying the nonlocal energy convolution.
    rows = [
        cu.real_space.KEdgeModulation(
            p.copy(),
            np.concatenate([r.single for r in group]),
            np.concatenate([r.full for r in group]),
            np.concatenate([r.residual for r in group]),
            group[0].channels,
        )
        for group in zip(*parts, strict=True)
    ]
    return sequence, rows, np.concatenate(bends, axis=1)


def predict(temperatures, *, workers=1, refine=False, executor="thread"):
    """Use up to four k workers. Parallel calls temporarily limit process BLAS.

    The optional process pool needs an importable main with an entry guard.
    The parent reissues worker warnings, including any double precision retry.
    """
    if executor not in ("thread", "process") or (
        executor == "process" and workers == 1
    ):
        raise ValueError("choose thread or use process with at least two workers")
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("workers must be an integer from one to four")
    if type(refine) is not bool:
        raise ValueError("refine must be boolean")
    t = np.asarray(temperatures)
    if (
        t.ndim != 1
        or not 1 <= t.size <= 10
        or t.dtype.kind not in "iuf"
        or not np.isfinite(t).all()
        or np.any(t < 0)
    ):
        raise ValueError("expected one to ten finite nonnegative temperatures")
    t = t.astype(float)
    sha = sources()
    electronic, phases = inputs()
    xyz, p, _, _ = electronic
    paths, rows, bends = _returns(electronic, phases, t, workers, refine, executor)
    base = []
    for bend, path, result in zip(bends, paths, rows, strict=True):
        np.testing.assert_array_equal(path["count"], cu.COUNT)
        np.testing.assert_array_equal(path["classes"], cu.CLASSES)
        np.testing.assert_array_equal(result.k, p)
        chi = cu.shells.assemble(xyz, result, path)["chi"]
        base.append(chi + bend)
    base = np.stack(base)
    kernel = model.kernel()
    chi, available = model.apply(base, kernel)
    if not np.isfinite(chi).all() or sources() != sha:
        raise ArithmeticError("nonfinite prediction or source changed")
    metadata = dict(
        sources=sha,
        workers=workers,
        executor=executor,
        refine=refine,
        model="Cu TF 32 poles + 60 bends + intrinsic point-hole satellites",
        grid="k in inverse angstroms, T in K, unweighted signed chi",
        theta_K=343,
        lmax=12,
        sites=177,
        half_length_A=8,
        shift_eV=0,
        step_eV=kernel.step_eV,
        mean_count=kernel.mean_count,
        overflow=kernel.overflow,
    )
    return dict(
        k=cu.GRID,
        k_input=np.arange(91) / 10,
        temperatures_K=t,
        chi=chi,
        available=available,
        chi_input=base,
        residual=np.stack([r.residual for r in rows]),
        metadata=json.dumps(metadata, allow_nan=False),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--temperatures", nargs="+", type=float, default=[293.0])
    ap.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    ap.add_argument(
        "--executor",
        default="thread",
        choices=("thread", "process"),
        help="process needs 2-4 workers and reissues worker warnings in the parent",
    )
    ap.add_argument(
        "--refine",
        action="store_true",
        help="Use complex64 factors with complex128 residual correction (needs csytrs)",
    )
    args = ap.parse_args()
    if args.out.suffix != ".npz" or args.out.exists():
        ap.error("provide a new .npz output")
    np.savez_compressed(
        args.out,
        **predict(
            args.temperatures,
            workers=args.workers,
            refine=args.refine,
            executor=args.executor,
        ),
    )
